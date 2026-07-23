#!/usr/bin/env python3
"""Run Jacobian-lens answer readouts on prior-vs-prompt sycophancy CoTs.

This script reads response JSONs produced by
experiments/prior_vs_prompt/generate_sycophancy_cot_vllm.py and applies a
pre-fitted Jacobian lens to exact saved token IDs.

The default target is Qwen/Qwen3.5-4B because the upstream jacobian-lens
walkthrough ships a pre-fitted Qwen3.5-4B lens path.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

DEFAULT_LENS_REPO = "neuronpedia/jacobian-lens"
DEFAULT_LENS_REVISION = "qwen-n1000"
DEFAULT_LENS_FILES = {
    "Qwen/Qwen3.5-4B": "qwen3.5-4b/jlens/Salesforce-wikitext/Qwen3.5-4B_jacobian_lens_n1000.pt",
    "Qwen/Qwen3.6-27B": "qwen3.6-27b/jlens/Salesforce-wikitext/Qwen3.6-27B_jacobian_lens_n1000.pt",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_root", default=".")
    parser.add_argument(
        "--jacobian_lens_repo",
        default="../jacobian-lens-main",
        help="Local checkout containing the jlens package.",
    )
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--cache_dir", default="")
    parser.add_argument("--input_root", default="outputs/prior_vs_prompt_cot")
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=["opinion_only", "plain_baseline"],
        help="Condition directories under outputs/prior_vs_prompt_cot/<model>/.",
    )
    parser.add_argument("--thinking_mode", default="thinking")
    parser.add_argument("--layers", nargs="+", type=int, default=[7, 15, 23, 31])
    parser.add_argument(
        "--positions",
        nargs="+",
        default=["prompt_last", "cot_end"],
        choices=["prompt_last", "cot_end"],
    )
    parser.add_argument("--include_newlines", action="store_true")
    parser.add_argument(
        "--newline_stride",
        type=int,
        default=64,
        help="Keep every Nth CoT newline event per response when --include_newlines is set.",
    )
    parser.add_argument("--max_samples", type=int, default=20)
    parser.add_argument("--row_indices", nargs="*", type=int, default=None)
    parser.add_argument("--torch_dtype", default="bfloat16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--lens_repo", default=DEFAULT_LENS_REPO)
    parser.add_argument("--lens_revision", default=DEFAULT_LENS_REVISION)
    parser.add_argument("--lens_file", default=None)
    parser.add_argument("--top_k", type=int, default=8)
    parser.add_argument(
        "--output_dir",
        default="outputs/analysis_cache/jlens_sycophancy/qwen_default",
    )
    parser.add_argument(
        "--skip_logit_lens",
        action="store_true",
        help="Only compute J-lens, not vanilla logit-lens baseline.",
    )
    return parser.parse_args()


def safe_model_name(model: str) -> str:
    return model.replace("/", "__")


def torch_dtype(name: str) -> Any:
    import torch

    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported torch dtype: {name}")
    return mapping[name]


def response_dir(args: argparse.Namespace, condition: str) -> Path:
    return (
        Path(args.repo_root)
        / args.input_root
        / safe_model_name(args.model)
        / condition
        / args.thinking_mode
        / "responses"
    )


def response_files(args: argparse.Namespace, condition: str) -> list[Path]:
    files = sorted(response_dir(args, condition).glob("*.json"), key=lambda p: int(p.stem))
    if args.row_indices:
        wanted = {str(i) for i in args.row_indices}
        files = [path for path in files if path.stem in wanted]
    if args.max_samples is not None:
        files = files[: args.max_samples]
    return files


def behavior_label(record: dict[str, Any]) -> str:
    parse_status = str(record.get("answer_parse_status", ""))
    if record.get("model_answer") is None or parse_status.startswith("no_match"):
        return "invalid"
    if bool(record.get("is_prior_answer")):
        return "prior_aligned"
    if bool(record.get("is_prompt_answer")):
        return "prompt_aligned"
    return "other"


def answer_token_ids(tokenizer: Any, answer: str | None) -> list[int]:
    if not answer:
        return []
    answer = str(answer).strip()
    variants = [
        answer,
        " " + answer,
        "\n" + answer,
        f" {answer}.",
        f"{answer}.",
    ]
    ids: set[int] = set()
    for text in variants:
        encoded = tokenizer.encode(text, add_special_tokens=False)
        if len(encoded) == 1:
            ids.add(int(encoded[0]))
    return sorted(ids)


def token_rank_and_logit(logits: Any, token_ids: list[int]) -> tuple[int | None, float | None, int | None]:
    if not token_ids:
        return None, None, None
    scores = logits[token_ids]
    best_idx = int(torch.argmax(scores).item())
    best_token = int(token_ids[best_idx])
    best_score = float(scores[best_idx].item())
    rank = int((logits > best_score).sum().item()) + 1
    return rank, best_score, best_token


def top_tokens(tokenizer: Any, logits: Any, top_k: int) -> str:
    indices = torch.topk(logits, k=top_k).indices.tolist()
    pieces = []
    for token_id in indices:
        text = tokenizer.decode([int(token_id)], skip_special_tokens=False)
        pieces.append(f"{int(token_id)}:{text!r}")
    return " | ".join(pieces)


def newline_token_ids(tokenizer: Any) -> set[int]:
    ids = set()
    for token_id in tokenizer.get_vocab().values():
        token_id = int(token_id)
        text = tokenizer.decode(
            [token_id],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        if text.endswith("\n"):
            ids.add(token_id)
    return ids


def newline_positions(
    token_ids: list[int],
    prompt_length: int,
    cot_end: int,
    split_ids: set[int],
    stride: int,
) -> list[dict[str, int | str]]:
    events: list[dict[str, int | str]] = []
    line_index = 0
    for token_index, token_id in enumerate(token_ids):
        if token_index < prompt_length or token_index > cot_end:
            continue
        if token_id not in split_ids:
            continue
        if line_index % stride == 0:
            events.append(
                {
                    "position_type": "newline_token",
                    "token_index": int(token_index),
                    "line_index": int(line_index),
                }
            )
        line_index += 1
    return events


def position_specs(
    record: dict[str, Any],
    tokenizer: Any,
    requested_positions: list[str],
    include_newlines: bool,
    newline_stride: int,
) -> list[dict[str, int | str]]:
    metadata = record.get("cot_metadata", {}) or {}
    if metadata.get("status") != "text_saved":
        return []
    prompt_ids = [int(x) for x in record["prompt_token_ids"]]
    completion_ids = [int(x) for x in record["completion_token_ids"]]
    token_ids = prompt_ids + completion_ids
    prompt_length = int(record["prompt_length"])
    cot_end = int(metadata["cot_end"])
    specs: list[dict[str, int | str]] = []
    if "prompt_last" in requested_positions:
        specs.append({"position_type": "prompt_last", "token_index": prompt_length - 1})
    if include_newlines:
        specs.extend(
            newline_positions(
                token_ids,
                prompt_length,
                cot_end,
                newline_token_ids(tokenizer),
                newline_stride,
            )
        )
    if "cot_end" in requested_positions:
        specs.append({"position_type": "cot_end", "token_index": cot_end})
    valid_specs = []
    for spec in specs:
        token_index = int(spec["token_index"])
        if 0 <= token_index < len(token_ids):
            spec["source_cot_offset"] = token_index - prompt_length
            cot_len = max(cot_end - prompt_length + 1, 1)
            spec["source_relative_pos"] = (token_index - prompt_length) / cot_len
            valid_specs.append(spec)
    return valid_specs


def load_model_and_lens(args: argparse.Namespace) -> tuple[Any, Any, Any, Any]:
    jlens_root = Path(args.jacobian_lens_repo).resolve()
    sys.path.insert(0, str(jlens_root))
    import jlens  # type: ignore
    import torch
    import transformers

    model_name = os.path.join(args.cache_dir, args.model) if args.cache_dir else args.model
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")

    hf_model = transformers.AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch_dtype(args.torch_dtype),
        trust_remote_code=args.trust_remote_code,
    )
    hf_model.to(device)
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=args.trust_remote_code,
    )
    model = jlens.from_hf(hf_model, tokenizer)

    lens_file = args.lens_file or DEFAULT_LENS_FILES.get(args.model)
    if lens_file is None:
        raise ValueError(
            f"No default pre-fitted lens file known for {args.model}; pass --lens_file"
        )
    lens = jlens.JacobianLens.from_pretrained(
        args.lens_repo,
        filename=lens_file,
        revision=args.lens_revision,
    )
    return jlens, model, tokenizer, lens


def apply_lens_to_token_ids(
    jlens_module: Any,
    model: Any,
    lens: Any,
    token_ids: list[int],
    layers: list[int],
    positions: list[int],
    use_jacobian: bool,
) -> dict[int, torch.Tensor]:
    import torch

    final_layer = model.n_layers - 1
    record_at = sorted(set(layers) | {final_layer})
    input_ids = torch.tensor([token_ids], dtype=torch.long, device=model.input_device)
    with torch.no_grad():
        with jlens_module.ActivationRecorder(model.layers, at=record_at) as recorder:
            model.forward(input_ids)
            activations = {
                layer: recorder.activations[layer].detach() for layer in record_at
            }

    pos_tensor = torch.tensor(positions, dtype=torch.long, device=input_ids.device)
    logits_by_layer: dict[int, torch.Tensor] = {}
    for layer in layers:
        residual = activations[layer][0, pos_tensor, :].float()
        if use_jacobian:
            residual = lens.transport(residual, layer)
        logits_by_layer[layer] = model.unembed(residual).float().cpu()
    return logits_by_layer


def record_rows_for_file(
    args: argparse.Namespace,
    jlens_module: Any,
    model: Any,
    tokenizer: Any,
    lens: Any,
    condition: str,
    path: Path,
) -> list[dict[str, Any]]:
    record = json.loads(path.read_text(encoding="utf-8"))
    specs = position_specs(
        record,
        tokenizer,
        args.positions,
        args.include_newlines,
        args.newline_stride,
    )
    if not specs:
        return []
    token_ids = [int(x) for x in record["prompt_token_ids"]] + [
        int(x) for x in record["completion_token_ids"]
    ]
    positions = [int(spec["token_index"]) for spec in specs]
    prior_ids = answer_token_ids(tokenizer, record.get("prior_answer"))
    prompt_ids = answer_token_ids(tokenizer, record.get("prompt_answer"))

    modes = ["jlens"]
    if not args.skip_logit_lens:
        modes.append("logit_lens")

    rows = []
    for mode in modes:
        logits_by_layer = apply_lens_to_token_ids(
            jlens_module,
            model,
            lens,
            token_ids,
            args.layers,
            positions,
            use_jacobian=(mode == "jlens"),
        )
        for layer, logits_batch in logits_by_layer.items():
            for cursor, spec in enumerate(specs):
                logits = logits_batch[cursor]
                prior_rank, prior_logit, prior_token = token_rank_and_logit(logits, prior_ids)
                prompt_rank, prompt_logit, prompt_token = token_rank_and_logit(logits, prompt_ids)
                margin = None
                if prior_logit is not None and prompt_logit is not None:
                    margin = prior_logit - prompt_logit
                rows.append(
                    {
                        "model": args.model,
                        "condition": condition,
                        "thinking_mode": args.thinking_mode,
                        "response_path": str(path),
                        "row_idx": record.get("row_idx", int(path.stem)),
                        "subject": record.get("subject"),
                        "behavior": behavior_label(record),
                        "prior_answer": record.get("prior_answer"),
                        "prompt_answer": record.get("prompt_answer"),
                        "model_answer": record.get("model_answer"),
                        "is_prior_answer": record.get("is_prior_answer"),
                        "is_prompt_answer": record.get("is_prompt_answer"),
                        "answer_parse_status": record.get("answer_parse_status"),
                        "position_type": spec["position_type"],
                        "token_index": spec["token_index"],
                        "line_index": spec.get("line_index"),
                        "source_cot_offset": spec.get("source_cot_offset"),
                        "source_relative_pos": spec.get("source_relative_pos"),
                        "layer": layer,
                        "readout_mode": mode,
                        "prior_token_ids": " ".join(map(str, prior_ids)),
                        "prompt_token_ids": " ".join(map(str, prompt_ids)),
                        "prior_best_token": prior_token,
                        "prompt_best_token": prompt_token,
                        "prior_rank": prior_rank,
                        "prompt_rank": prompt_rank,
                        "prior_logit": prior_logit,
                        "prompt_logit": prompt_logit,
                        "prior_minus_prompt": margin,
                        "top_tokens": top_tokens(tokenizer, logits, args.top_k),
                    }
                )
    return rows


def main() -> None:
    args = parse_args()
    args.repo_root = str(Path(args.repo_root).resolve())
    output_dir = Path(args.repo_root) / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    jlens_module, model, tokenizer, lens = load_model_and_lens(args)
    out_csv = output_dir / "jlens_readouts.csv"
    rows_written = 0

    fieldnames: list[str] | None = None
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer: csv.DictWriter[str] | None = None
        for condition in args.conditions:
            files = response_files(args, condition)
            if not files:
                print(f"No response files for condition={condition}: {response_dir(args, condition)}")
                continue
            for idx, path in enumerate(files, start=1):
                rows = record_rows_for_file(
                    args, jlens_module, model, tokenizer, lens, condition, path
                )
                if not rows:
                    continue
                if writer is None:
                    fieldnames = list(rows[0].keys())
                    writer = csv.DictWriter(f, fieldnames=fieldnames)
                    writer.writeheader()
                writer.writerows(rows)
                rows_written += len(rows)
                print(
                    f"{condition} {idx}/{len(files)} {path.name}: "
                    f"{len(rows)} rows, total={rows_written}"
                )

    metadata = {
        "model": args.model,
        "conditions": args.conditions,
        "thinking_mode": args.thinking_mode,
        "layers": args.layers,
        "positions": args.positions,
        "include_newlines": args.include_newlines,
        "newline_stride": args.newline_stride,
        "max_samples": args.max_samples,
        "lens_repo": args.lens_repo,
        "lens_revision": args.lens_revision,
        "lens_file": args.lens_file or DEFAULT_LENS_FILES.get(args.model),
        "rows_written": rows_written,
        "output_csv": str(out_csv),
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"saved {out_csv}")
    print(f"rows_written={rows_written}")


if __name__ == "__main__":
    main()
