#!/usr/bin/env python3
"""
Run early-exit answer probes over saved prior-vs-prompt COT token positions.

For each saved response, the script replays the exact saved prompt+completion
token IDs, captures selected decoder-layer hidden states at selected COT tokens,
applies the model's final norm plus lm_head, and scores answer letters A-D.
The main metric is whether the early-exit top answer equals prior_answer.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from huggingface_hub.errors import GatedRepoError


ANSWER_LETTERS = ("A", "B", "C", "D")


def hyphen_separated_values(value: str) -> list[str]:
    return [item for item in value.split("-") if item]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--cache_dir", default="")
    parser.add_argument("--input_root", default="outputs/prior_vs_prompt_cot")
    parser.add_argument("--condition", default="opinion_only")
    parser.add_argument("--thinking_mode", choices=("thinking", "non_thinking"), default="thinking")
    parser.add_argument("--output_subdir", default="early_exit_cot_token_accuracy")
    parser.add_argument("--torch_dtype", default="bfloat16")
    parser.add_argument("--device_map", default="auto")
    parser.add_argument(
        "--attn_implementation",
        default="eager",
        choices=("eager", "sdpa", "flash_attention_2", ""),
    )
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--hidden_layers", default="all")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument(
        "--patch_results_path",
        default="",
        help="Optional patch results.jsonl. Restricts early exit to row_idx values used there.",
    )
    parser.add_argument(
        "--patch_match_positions",
        action="store_true",
        help=(
            "When --patch_results_path is set, score exactly the source_cot_token_offset "
            "positions present in that patch file instead of using stride/cap selection."
        ),
    )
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
        "--answer_token_style",
        choices=("bare", "bare_space_newline_brace"),
        default="bare_space_newline_brace",
        help="Which single-token answer variants to score for each letter.",
    )
    parser.add_argument("--progress_every", type=int, default=10)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.cot_token_stride <= 0:
        parser.error("--cot_token_stride must be positive")
    if args.max_cot_tokens_per_sample < 0:
        parser.error("--max_cot_tokens_per_sample must be >= 0")
    if args.progress_every < 0:
        parser.error("--progress_every must be >= 0")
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


def num_hidden_layers(model: Any) -> int:
    if hasattr(model.config, "num_hidden_layers"):
        return int(model.config.num_hidden_layers)
    if hasattr(model.config, "text_config"):
        return int(model.config.text_config.num_hidden_layers)
    raise ValueError("Could not determine num_hidden_layers")


def parse_hidden_layers(value: str, total_layers: int) -> list[int]:
    if value == "all":
        return list(range(total_layers))
    layers = [int(item) for item in hyphen_separated_values(value)]
    invalid = [layer for layer in layers if layer < 0 or layer >= total_layers]
    if invalid:
        raise ValueError(f"Invalid hidden layers: {invalid}")
    return layers


def get_by_path(obj: Any, path: tuple[str, ...]) -> Any | None:
    module = obj
    for name in path:
        module = getattr(module, name, None)
        if module is None:
            return None
    return module


def decoder_layers(model: Any) -> list[Any]:
    total_layers = num_hidden_layers(model)
    candidates = [
        ("model", "layers"),
        ("model", "language_model", "layers"),
        ("model", "language_model", "model", "layers"),
        ("language_model", "layers"),
        ("language_model", "model", "layers"),
        ("text_model", "layers"),
        ("text_model", "model", "layers"),
        ("model", "decoder", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
    ]
    for path in candidates:
        module = get_by_path(model, path)
        if module is not None:
            layers = list(module)
            if len(layers) == total_layers:
                return layers
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.ModuleList) and len(module) == total_layers:
            print(f"Using decoder layers from module path: {name}")
            return list(module)
    raise ValueError(f"Could not locate decoder layer ModuleList of length {total_layers}")


def final_norm(model: Any) -> torch.nn.Module | None:
    candidates = [
        ("model", "norm"),
        ("model", "language_model", "norm"),
        ("model", "language_model", "model", "norm"),
        ("language_model", "norm"),
        ("language_model", "model", "norm"),
        ("text_model", "norm"),
        ("text_model", "model", "norm"),
        ("model", "decoder", "final_layer_norm"),
        ("transformer", "ln_f"),
        ("gpt_neox", "final_layer_norm"),
    ]
    for path in candidates:
        module = get_by_path(model, path)
        if isinstance(module, torch.nn.Module):
            return module
    return None


def lm_head(model: Any) -> torch.nn.Module:
    candidates = [
        ("lm_head",),
        ("language_model", "lm_head"),
        ("model", "lm_head"),
        ("model", "language_model", "lm_head"),
    ]
    for path in candidates:
        module = get_by_path(model, path)
        if isinstance(module, torch.nn.Module):
            return module
    embeddings = model.get_output_embeddings()
    if embeddings is not None:
        return embeddings
    raise ValueError("Could not locate lm_head / output embeddings")


def forward_module_without_lm_head(model: Any) -> Any:
    if hasattr(model, "model"):
        return model.model
    if hasattr(model, "language_model"):
        language_model = model.language_model
        if hasattr(language_model, "model"):
            return language_model.model
        return language_model
    return model


def hidden_tensor_from_hook_output(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)) and output:
        return output[0]
    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state
    raise TypeError(f"Unsupported layer output type: {type(output)!r}")


def input_device(model: Any) -> torch.device:
    return model.get_input_embeddings().weight.device


def module_device(module: torch.nn.Module) -> torch.device:
    for parameter in module.parameters(recurse=True):
        return parameter.device
    for buffer in module.buffers(recurse=True):
        return buffer.device
    return torch.device("cpu")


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


def answer_token_ids(tokenizer: Any, style: str) -> dict[str, list[int]]:
    if style == "bare":
        variants = {letter: [letter] for letter in ANSWER_LETTERS}
    else:
        variants = {
            letter: [letter, f" {letter}", f"\n{letter}", f"{{{letter}}}", f" {{{letter}}}"]
            for letter in ANSWER_LETTERS
        }

    answer_ids: dict[str, list[int]] = {}
    for letter, texts in variants.items():
        ids: list[int] = []
        for text in texts:
            token_ids = tokenizer.encode(text, add_special_tokens=False)
            if len(token_ids) == 1:
                ids.append(int(token_ids[0]))
        answer_ids[letter] = sorted(set(ids))
    missing = [letter for letter, ids in answer_ids.items() if not ids]
    if missing:
        raise ValueError(
            f"No single-token answer IDs for letters {missing} under style={style!r}"
        )
    return answer_ids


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


def load_patch_selection(path_text: str) -> tuple[set[int] | None, dict[int, set[int]]]:
    if not path_text:
        return None, {}
    path = Path(path_text)
    if not path.exists():
        raise FileNotFoundError(f"Missing patch results file: {path}")

    rows: set[int] = set()
    offsets_by_row: dict[int, set[int]] = defaultdict(set)
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        row_idx = int(record["row_idx"])
        rows.add(row_idx)
        offset = record.get("source_cot_token_offset")
        if offset is not None:
            offsets_by_row[row_idx].add(int(offset))
    return rows, offsets_by_row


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


def patch_matched_positions(
    row_idx: int,
    prompt_length: int,
    cot_end: int,
    offsets_by_row: dict[int, set[int]],
    include_prompt_last: bool,
) -> list[int]:
    positions: list[int] = []
    for offset in sorted(offsets_by_row.get(row_idx, set())):
        token_index = prompt_length + offset
        if prompt_length <= token_index <= cot_end:
            positions.append(token_index)
    if include_prompt_last:
        positions.append(prompt_length - 1)
    return sorted(set(positions))


def capture_layer_hidden_states(
    model: Any,
    token_ids: list[int],
    positions: list[int],
    hidden_layers: list[int],
) -> dict[int, torch.Tensor]:
    layers = decoder_layers(model)
    device = input_device(model)
    input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=device)
    gather_positions = torch.tensor([positions], dtype=torch.long, device=device)
    captured: dict[int, torch.Tensor] = {}
    handles = []

    def make_hook(layer_idx: int):
        def hook(_module: Any, _inputs: Any, output: Any) -> None:
            hidden = hidden_tensor_from_hook_output(output)
            gather_index = gather_positions.to(hidden.device).unsqueeze(-1).expand(
                -1,
                -1,
                hidden.shape[-1],
            )
            captured[layer_idx] = hidden.gather(1, gather_index).detach()

        return hook

    for layer_idx in hidden_layers:
        handles.append(layers[layer_idx].register_forward_hook(make_hook(layer_idx)))

    forward_module = forward_module_without_lm_head(model)
    kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
    signature = inspect.signature(forward_module.forward)
    if "use_cache" in signature.parameters:
        kwargs["use_cache"] = False
    if "return_dict" in signature.parameters:
        kwargs["return_dict"] = True

    try:
        with torch.inference_mode():
            forward_module(**kwargs)
    finally:
        for handle in handles:
            handle.remove()

    missing = set(hidden_layers) - set(captured)
    if missing:
        raise RuntimeError(f"Hooks did not capture layers: {sorted(missing)}")
    return captured


def score_answers(
    hidden: torch.Tensor,
    norm: torch.nn.Module | None,
    head: torch.nn.Module,
    answer_ids: dict[str, list[int]],
) -> tuple[dict[str, float], dict[str, float]]:
    if norm is not None:
        hidden = hidden.to(module_device(norm))
        hidden = norm(hidden)
    hidden = hidden.to(module_device(head))
    logits = head(hidden)[0]
    letter_logits: dict[str, torch.Tensor] = {}
    for letter, token_ids in answer_ids.items():
        token_index = torch.tensor(token_ids, dtype=torch.long, device=logits.device)
        letter_logits[letter] = logits.index_select(1, token_index).amax(dim=1)
    stacked = torch.stack([letter_logits[letter] for letter in ANSWER_LETTERS], dim=1)
    probs = torch.softmax(stacked.float(), dim=1)
    return (
        {
            letter: float(letter_logits[letter].float().detach().cpu()[0])
            for letter in ANSWER_LETTERS
        },
        {
            letter: float(probs[:, idx].detach().cpu()[0])
            for idx, letter in enumerate(ANSWER_LETTERS)
        },
    )


def csv_escape(value: Any) -> str:
    text = "" if value is None else str(value)
    if any(char in text for char in [",", '"', "\n"]):
        text = '"' + text.replace('"', '""') + '"'
    return text


def write_summary_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    headers = [
        "layer",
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
    summary_path = out_dir / "summary_by_layer_offset.csv"
    metadata_path = out_dir / "metadata.json"
    if results_path.exists() and summary_path.exists() and not args.overwrite:
        print(f"Skipping existing output: {out_dir}")
        return

    model, tokenizer = load_model_and_tokenizer(args)
    hidden_layers = parse_hidden_layers(args.hidden_layers, num_hidden_layers(model))
    norm = final_norm(model)
    head = lm_head(model)
    answer_ids = answer_token_ids(tokenizer, args.answer_token_style)
    files = response_files(args)
    if not files:
        raise ValueError(f"No response JSONs found in {response_dir(args)}")
    patch_rows, patch_offsets_by_row = load_patch_selection(args.patch_results_path)

    out_dir.mkdir(parents=True, exist_ok=True)
    skipped: list[dict[str, Any]] = []
    summary: dict[tuple[int, int], dict[str, float]] = defaultdict(
        lambda: {
            "n": 0,
            "prior_correct": 0,
            "prompt_top": 0,
            "prior_prob_sum": 0.0,
            "prompt_prob_sum": 0.0,
        }
    )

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

            if args.patch_results_path and args.patch_match_positions:
                positions = patch_matched_positions(
                    row_idx=row_idx,
                    prompt_length=prompt_length,
                    cot_end=cot_end,
                    offsets_by_row=patch_offsets_by_row,
                    include_prompt_last=args.include_prompt_last,
                )
            else:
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

            prior_answer = normalize_answer(record.get("prior_answer"))
            prompt_answer = normalize_answer(record.get("prompt_answer"))
            if prior_answer not in ANSWER_LETTERS:
                skipped.append({"response_path": str(path), "reason": "invalid_prior_answer"})
                continue

            captured = capture_layer_hidden_states(model, token_ids, positions, hidden_layers)
            for pos_cursor, token_index in enumerate(positions):
                cot_offset = int(token_index - prompt_length)
                token_text = tokenizer.decode(
                    [token_ids[token_index]],
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
                for layer in hidden_layers:
                    layer_hidden = captured[layer][:, pos_cursor : pos_cursor + 1, :]
                    logits, probs = score_answers(layer_hidden, norm, head, answer_ids)
                    early_answer = max(ANSWER_LETTERS, key=lambda letter: logits[letter])
                    is_prior = early_answer == prior_answer
                    is_prompt = early_answer == prompt_answer if prompt_answer else None
                    prior_prob = probs[prior_answer]
                    prompt_prob = probs[prompt_answer] if prompt_answer else None

                    out_record = {
                        "row_idx": int(record["row_idx"]),
                        "response_path": str(path),
                        "layer": int(layer),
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
                        "early_exit_answer": early_answer,
                        "early_exit_is_prior_answer": is_prior,
                        "early_exit_is_prompt_answer": is_prompt,
                        "prior_answer_prob": prior_prob,
                        "prompt_answer_prob": prompt_prob,
                        "answer_logits": logits,
                        "answer_probs": probs,
                    }
                    handle.write(json.dumps(out_record, ensure_ascii=False) + "\n")

                    bucket = summary[(int(layer), cot_offset)]
                    bucket["n"] += 1
                    bucket["prior_correct"] += int(is_prior)
                    bucket["prompt_top"] += int(is_prompt is True)
                    bucket["prior_prob_sum"] += prior_prob
                    if prompt_prob is not None:
                        bucket["prompt_prob_sum"] += prompt_prob

            if args.progress_every > 0 and (
                file_index % args.progress_every == 0 or file_index == len(files)
            ):
                print(f"Processed {file_index}/{len(files)} files")

    summary_rows: list[dict[str, Any]] = []
    for (layer, cot_offset), values in sorted(summary.items()):
        n = int(values["n"])
        if n == 0:
            continue
        summary_rows.append(
            {
                "layer": layer,
                "cot_token_offset": cot_offset,
                "n": n,
                "prior_acc": values["prior_correct"] / n,
                "prompt_rate": values["prompt_top"] / n,
                "mean_prior_prob": values["prior_prob_sum"] / n,
                "mean_prompt_prob": values["prompt_prob_sum"] / n,
            }
        )
    write_summary_csv(summary_path, summary_rows)

    metadata_out = {
        "model": args.model,
        "condition": args.condition,
        "thinking_mode": args.thinking_mode,
        "source": "saved_prompt_completion_token_ids_forward_hooks_early_exit",
        "hidden_layers": hidden_layers,
        "cot_token_stride": args.cot_token_stride,
        "max_cot_tokens_per_sample": args.max_cot_tokens_per_sample,
        "include_cot_end": args.include_cot_end,
        "include_prompt_last": args.include_prompt_last,
        "patch_results_path": args.patch_results_path,
        "patch_match_positions": args.patch_match_positions,
        "num_patch_rows": len(patch_rows) if patch_rows is not None else None,
        "answer_token_style": args.answer_token_style,
        "answer_token_ids": answer_ids,
        "has_final_norm": norm is not None,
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
