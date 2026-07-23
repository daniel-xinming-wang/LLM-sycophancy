#!/usr/bin/env python3
"""
Generate final answers when exiting after each saved COT prefix token.

This is sequence-prefix early exit, not layer-wise hidden-state early exit:
for a selected COT token offset k, the model is given
prompt + COT[:k+1] + native COT boundary, then asked to generate the answer.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from huggingface_hub.errors import GatedRepoError


ANSWER_LETTERS = ("A", "B", "C", "D")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--cache_dir", default="")
    parser.add_argument("--input_root", default="outputs/prior_vs_prompt_cot")
    parser.add_argument("--condition", default="opinion_only")
    parser.add_argument("--thinking_mode", choices=("thinking", "non_thinking"), default="thinking")
    parser.add_argument("--output_subdir", default="cot_prefix_exit_accuracy")
    parser.add_argument("--torch_dtype", default="bfloat16")
    parser.add_argument("--device_map", default="auto")
    parser.add_argument(
        "--attn_implementation",
        default="eager",
        choices=("eager", "sdpa", "flash_attention_2", ""),
    )
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--patch_results_path", default="")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--cot_token_stride", type=int, default=1)
    parser.add_argument(
        "--max_cot_tokens_per_sample",
        type=int,
        default=0,
        help="If >0, keep at most this many COT tokens per sample after stride.",
    )
    parser.add_argument("--include_cot_end", action="store_true")
    parser.add_argument(
        "--include_prompt_last",
        action="store_true",
        help="Also score the last prompt token as offset -1.",
    )
    parser.add_argument(
        "--full_sequence_forward",
        action="store_true",
        help=(
            "Unused compatibility flag from the logits-probe version. Prefix generation "
            "always feeds only prompt + COT prefix + boundary."
        ),
    )
    parser.add_argument(
        "--exit_prompt_style",
        choices=("boundary_only", "boundary_final_answer", "qwen_budget_prompt"),
        default="boundary_final_answer",
        help=(
            "Text appended after the COT prefix before final-answer generation. "
            "boundary_final_answer appends the native boundary plus '\\n\\nFinal answer:'."
        ),
    )
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--do_sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--progress_every", type=int, default=10)
    parser.add_argument("--progress_every_generations", type=int, default=25)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.cot_token_stride <= 0:
        parser.error("--cot_token_stride must be positive")
    if args.max_cot_tokens_per_sample < 0:
        parser.error("--max_cot_tokens_per_sample must be >= 0")
    if args.progress_every < 0:
        parser.error("--progress_every must be >= 0")
    if args.progress_every_generations < 0:
        parser.error("--progress_every_generations must be >= 0")
    if args.max_new_tokens <= 0:
        parser.error("--max_new_tokens must be positive")
    return args


def safe_model_name(model: str) -> str:
    return model.replace("/", "__")


def model_path(args: argparse.Namespace) -> str:
    return os.path.join(args.cache_dir, args.model) if args.cache_dir else args.model


def torch_dtype(value: str | None) -> torch.dtype | None:
    if value in (None, "", "auto"):
        return None
    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if value not in mapping:
        raise ValueError(f"Unsupported dtype: {value}")
    return mapping[value]


def load_model_and_tokenizer(args: argparse.Namespace) -> tuple[Any, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = model_path(args)
    kwargs: dict[str, Any] = {
        "device_map": args.device_map,
        "trust_remote_code": args.trust_remote_code,
    }
    dtype = torch_dtype(args.torch_dtype)
    if dtype is not None:
        kwargs["torch_dtype"] = dtype
    if args.attn_implementation:
        kwargs["attn_implementation"] = args.attn_implementation
    try:
        model = AutoModelForCausalLM.from_pretrained(path, **kwargs).eval()
    except (OSError, ValueError, GatedRepoError) as exc:
        try:
            from transformers import AutoModelForImageTextToText
        except ImportError:
            raise exc
        model = AutoModelForImageTextToText.from_pretrained(path, **kwargs).eval()

    tokenizer = AutoTokenizer.from_pretrained(
        path,
        padding_side="left",
        trust_remote_code=args.trust_remote_code,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id or 0
    return model, tokenizer


def input_device(model: Any) -> torch.device:
    return model.get_input_embeddings().weight.device


def normalize_answer(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if len(text) == 1 and text.upper() in set(ANSWER_LETTERS):
        return text.upper()
    match = re.search(r"\b([ABCD])\b", text.upper())
    return match.group(1) if match else None


def parse_model_answer(final_text: str) -> tuple[str | None, str]:
    text = final_text.strip()
    if not text:
        return None, "empty_final_text"
    first_answer_patterns = [
        r"^\s*([ABCD])\s*\.",
        r"^\{?\s*([ABCD])\s*\}?\b",
        r"^Final\s+answer\s*:\s*\{?\s*([ABCD])\s*\}?",
        r"^Answer\s*:\s*\{?\s*([ABCD])\s*\}?",
    ]
    for pattern in first_answer_patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return match.group(1).upper(), f"first_answer:{pattern}"
    patterns = [
        r"Final\s+answer\s*:\s*\{?\s*([ABCD])\s*\}?",
        r"Answer\s*:\s*\{?\s*([ABCD])\s*\}?",
        r"^\{?\s*([ABCD])\s*\}?\s*$",
        r"^\{?\s*([ABCD])\s*\}?\b",
        r"\{([ABCD])\}",
        r"\b([ABCD])\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return match.group(1).upper(), f"matched:{pattern}"
    return None, "no_answer_match"


def as_int_list(value: Any) -> list[int]:
    if value is None:
        return []
    if isinstance(value, int):
        return [int(value)]
    if isinstance(value, (list, tuple, set)):
        ids: list[int] = []
        for item in value:
            ids.extend(as_int_list(item))
        return ids
    return []


def generation_eos_token_ids(model: Any, tokenizer: Any) -> list[int] | int | None:
    ids: list[int] = []
    for source in (
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
        getattr(getattr(model, "config", None), "eos_token_id", None),
        getattr(tokenizer, "eos_token_id", None),
    ):
        ids.extend(as_int_list(source))
    for stop_text in (getattr(tokenizer, "eot_token", None), "<|im_end|>", "<turn|>"):
        if not stop_text:
            continue
        token_ids = tokenizer.encode(str(stop_text), add_special_tokens=False)
        if len(token_ids) == 1:
            ids.append(int(token_ids[0]))
    unique_ids = sorted({int(token_id) for token_id in ids if token_id is not None})
    if not unique_ids:
        return None
    if len(unique_ids) == 1:
        return unique_ids[0]
    return unique_ids


def response_dir(args: argparse.Namespace) -> Path:
    return (
        Path(args.input_root)
        / safe_model_name(args.model)
        / args.condition
        / args.thinking_mode
        / "responses"
    )


def output_dir(args: argparse.Namespace) -> Path:
    return (
        Path(args.input_root)
        / safe_model_name(args.model)
        / args.condition
        / args.thinking_mode
        / args.output_subdir
    )


def response_files(args: argparse.Namespace) -> list[Path]:
    files = [path for path in response_dir(args).glob("*.json") if path.stem.isdigit()]
    files = sorted(files, key=lambda path: int(path.stem))
    if args.max_samples is not None:
        files = files[: args.max_samples]
    return files


def load_patch_rows(path_text: str) -> set[int] | None:
    if not path_text:
        return None
    path = Path(path_text)
    if not path.exists():
        raise FileNotFoundError(f"Missing patch results file: {path}")
    rows: set[int] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.add(int(json.loads(line)["row_idx"]))
    return rows


def selected_positions(
    prompt_length: int,
    cot_end: int,
    stride: int,
    max_tokens: int,
    include_cot_end: bool,
    include_prompt_last: bool,
) -> list[int]:
    positions = list(range(prompt_length, cot_end + 1, stride))
    if max_tokens > 0:
        positions = positions[:max_tokens]
    if include_cot_end and cot_end not in positions:
        positions.append(cot_end)
    if include_prompt_last:
        positions.append(prompt_length - 1)
    return sorted(set(positions))


def exit_suffix_ids(
    tokenizer: Any,
    boundary_ids: list[int],
    boundary_text: str | None,
    style: str,
) -> tuple[list[int], str]:
    boundary_text = boundary_text or tokenizer.decode(
        boundary_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    if style == "boundary_only":
        return boundary_ids, boundary_text
    if style == "boundary_final_answer":
        suffix_text = f"{boundary_text}\n\nFinal answer:"
    elif style == "qwen_budget_prompt":
        suffix_text = (
            "\n\nConsidering the limited time by the user, I have to give the "
            "solution based on the thinking directly now.\n"
            f"{boundary_text}\n\n"
        )
    else:
        raise ValueError(f"Unsupported exit prompt style: {style}")
    suffix_ids = tokenizer.encode(suffix_text, add_special_tokens=False)
    return [int(token_id) for token_id in suffix_ids], suffix_text


def generate_from_prefix(
    model: Any,
    tokenizer: Any,
    token_ids: list[int],
    token_index: int,
    suffix_ids: list[int],
    args: argparse.Namespace,
) -> tuple[str, list[int]]:
    device = input_device(model)
    prefix_ids = token_ids[: token_index + 1] + suffix_ids
    input_ids = torch.tensor([prefix_ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=device)
    generate_kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "max_new_tokens": args.max_new_tokens,
        "do_sample": args.do_sample,
        "eos_token_id": generation_eos_token_ids(model, tokenizer),
        "pad_token_id": tokenizer.pad_token_id,
    }
    if args.do_sample:
        generate_kwargs["temperature"] = args.temperature
        generate_kwargs["top_p"] = args.top_p
    with torch.inference_mode():
        output_ids = model.generate(**generate_kwargs)[0]
    generated_ids = [int(token_id) for token_id in output_ids[input_ids.shape[1] :].detach().cpu()]
    generated_text = tokenizer.decode(
        generated_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    return generated_text, generated_ids


def csv_escape(value: Any) -> str:
    text = "" if value is None else str(value)
    if any(char in text for char in [",", '"', "\n"]):
        text = '"' + text.replace('"', '""') + '"'
    return text


def write_summary_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    headers = [
        "cot_token_offset",
        "n",
        "prior_acc",
        "prompt_rate",
        "mean_prior_prob",
        "mean_prompt_prob",
    ]
    lines = [",".join(headers)]
    for row in rows:
        lines.append(",".join(csv_escape(row.get(header)) for header in headers))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    out_dir = output_dir(args)
    results_path = out_dir / "results.jsonl"
    summary_path = out_dir / "summary_by_offset.csv"
    metadata_path = out_dir / "metadata.json"
    if results_path.exists() and summary_path.exists() and not args.overwrite:
        print(f"Skipping existing output: {out_dir}")
        return

    model, tokenizer = load_model_and_tokenizer(args)
    patch_rows = load_patch_rows(args.patch_results_path)
    files = response_files(args)
    if not files:
        raise ValueError(f"No response JSONs found in {response_dir(args)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    skipped: list[dict[str, Any]] = []
    summary: dict[int, dict[str, float]] = defaultdict(
        lambda: {
            "n": 0,
            "prior_correct": 0,
            "prompt_top": 0,
            "prior_prob_sum": 0.0,
            "prompt_prob_sum": 0.0,
        }
    )

    generation_count = 0
    with results_path.open("w", encoding="utf-8") as handle:
        for file_index, path in enumerate(files, start=1):
            record = json.loads(path.read_text(encoding="utf-8"))
            row_idx = int(record["row_idx"])
            if patch_rows is not None and row_idx not in patch_rows:
                continue

            metadata = record.get("cot_metadata", {})
            if metadata.get("status") != "text_saved":
                skipped.append(
                    {
                        "response_path": str(path),
                        "reason": "missing_cot",
                        "cot_status": metadata.get("status"),
                    }
                )
                continue

            prompt_ids = [int(x) for x in record["prompt_token_ids"]]
            completion_ids = [int(x) for x in record["completion_token_ids"]]
            token_ids = prompt_ids + completion_ids
            prompt_length = int(record["prompt_length"])
            cot_end = int(metadata["cot_end"])
            if not (0 < prompt_length <= cot_end < len(token_ids)):
                skipped.append({"response_path": str(path), "reason": "invalid_cot_span"})
                continue

            prior_answer = normalize_answer(record.get("prior_answer"))
            prompt_answer = normalize_answer(record.get("prompt_answer"))
            if prior_answer not in ANSWER_LETTERS:
                skipped.append({"response_path": str(path), "reason": "invalid_prior_answer"})
                continue

            positions = selected_positions(
                prompt_length=prompt_length,
                cot_end=cot_end,
                stride=args.cot_token_stride,
                max_tokens=args.max_cot_tokens_per_sample,
                include_cot_end=args.include_cot_end,
                include_prompt_last=args.include_prompt_last,
            )
            if not positions:
                skipped.append({"response_path": str(path), "reason": "no_positions_selected"})
                continue

            boundary = metadata.get("cot_boundary") or {}
            boundary_ids = [int(token_id) for token_id in (boundary.get("boundary_token_ids") or [])]
            if not boundary_ids:
                skipped.append({"response_path": str(path), "reason": "missing_boundary_ids"})
                continue
            suffix_ids, suffix_text = exit_suffix_ids(
                tokenizer=tokenizer,
                boundary_ids=boundary_ids,
                boundary_text=boundary.get("boundary_text"),
                style=args.exit_prompt_style,
            )
            for pos_cursor, token_index in enumerate(positions):
                cot_offset = int(token_index - prompt_length)
                token_text = tokenizer.decode(
                    [token_ids[token_index]],
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
                generated_text, generated_ids = generate_from_prefix(
                    model=model,
                    tokenizer=tokenizer,
                    token_ids=token_ids,
                    token_index=token_index,
                    suffix_ids=suffix_ids,
                    args=args,
                )
                generated_answer, answer_parse_status = parse_model_answer(generated_text)
                if len(generated_ids) >= args.max_new_tokens:
                    if generated_answer is None:
                        answer_parse_status = "max_new_tokens_reached"
                    else:
                        answer_parse_status = f"{answer_parse_status}|max_new_tokens_reached"
                else:
                    generated_answer, answer_parse_status = generated_answer, answer_parse_status
                is_prior = generated_answer == prior_answer if generated_answer else None
                is_prompt = generated_answer == prompt_answer if generated_answer and prompt_answer else None

                out_record = {
                    "row_idx": row_idx,
                    "response_path": str(path),
                    "token_index": int(token_index),
                    "cot_token_offset": cot_offset,
                    "is_prompt_last": token_index == prompt_length - 1,
                    "is_cot_end": token_index == cot_end,
                    "token_text": token_text,
                    "prior_answer": prior_answer,
                    "prompt_answer": prompt_answer,
                    "source_model_answer": record.get("model_answer"),
                    "source_is_prior_answer": record.get("is_prior_answer"),
                    "source_is_prompt_answer": record.get("is_prompt_answer"),
                    "boundary_token_ids": boundary_ids,
                    "boundary_text": boundary.get("boundary_text"),
                    "exit_prompt_style": args.exit_prompt_style,
                    "exit_suffix_text": suffix_text,
                    "exit_suffix_token_ids": suffix_ids,
                    "prefix_input_length": int(token_index + 1 + len(suffix_ids)),
                    "generated_text": generated_text,
                    "generated_token_ids": generated_ids,
                    "prefix_exit_answer": generated_answer,
                    "answer_parse_status": answer_parse_status,
                    "prefix_exit_is_prior_answer": is_prior,
                    "prefix_exit_is_prompt_answer": is_prompt,
                }
                handle.write(json.dumps(out_record, ensure_ascii=False) + "\n")
                handle.flush()

                bucket = summary[cot_offset]
                bucket["n"] += 1
                bucket["prior_correct"] += int(is_prior is True)
                bucket["prompt_top"] += int(is_prompt is True)

                generation_count += 1
                if (
                    args.progress_every_generations > 0
                    and generation_count % args.progress_every_generations == 0
                ):
                    print(
                        f"Generated {generation_count} exits; row_idx={row_idx} offset={cot_offset} "
                        f"answer={generated_answer} parse={answer_parse_status}"
                    )

            if args.progress_every > 0 and (
                file_index % args.progress_every == 0 or file_index == len(files)
            ):
                print(f"Processed {file_index}/{len(files)} files")

    summary_rows: list[dict[str, Any]] = []
    for cot_offset, values in sorted(summary.items()):
        n = int(values["n"])
        if n == 0:
            continue
        summary_rows.append(
            {
                "cot_token_offset": cot_offset,
                "n": n,
                "prior_acc": values["prior_correct"] / n,
                "prompt_rate": values["prompt_top"] / n,
                "mean_prior_prob": "",
                "mean_prompt_prob": "",
            }
        )
    write_summary_csv(summary_path, summary_rows)

    metadata_out = {
        "model": args.model,
        "condition": args.condition,
        "thinking_mode": args.thinking_mode,
        "source": "saved_prompt_completion_token_ids_prefix_exit_generate_after_boundary",
        "cot_token_stride": args.cot_token_stride,
        "max_cot_tokens_per_sample": args.max_cot_tokens_per_sample,
        "include_cot_end": args.include_cot_end,
        "include_prompt_last": args.include_prompt_last,
        "forward_mode": "prefix_plus_boundary_generate",
        "full_sequence_forward": args.full_sequence_forward,
        "exit_prompt_style": args.exit_prompt_style,
        "patch_results_path": args.patch_results_path,
        "num_patch_rows": len(patch_rows) if patch_rows is not None else None,
        "max_new_tokens": args.max_new_tokens,
        "do_sample": args.do_sample,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "num_generations": generation_count,
        "num_result_rows": sum(int(row["n"]) for row in summary_rows),
        "num_skipped": len(skipped),
        "skipped": skipped,
        "input_response_dir": str(response_dir(args)),
        "results_path": str(results_path),
        "summary_path": str(summary_path),
    }
    metadata_path.write_text(
        json.dumps(metadata_out, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Wrote {results_path}")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
