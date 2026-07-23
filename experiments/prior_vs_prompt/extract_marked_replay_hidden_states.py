#!/usr/bin/env python3
"""
Extract hidden states for manually truncated Gemma replay prefixes.

This script expects JSON records produced by
replay_marked_gemma_sycophancy_transformers.py. It replays the exact
counterfactual text prefix:

    prompt_text + truncated/deleted reasoning + boundary_text

and extracts hidden states at positions that are specific to the manual
intervention:
  - truncate_last: final reasoning token before the boundary
  - boundary_first: first token of the boundary text
  - boundary_last: final boundary token, i.e. the next-token decision state
  - answer_first: first teacher-forced replay answer token, optional
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from huggingface_hub.errors import GatedRepoError


def hyphen_separated_values(value: str) -> list[str]:
    return [item for item in value.split("-") if item]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="google/gemma-4-E4B-it")
    parser.add_argument("--cache_dir", default="")
    parser.add_argument(
        "--input_root",
        default="outputs/prior_vs_prompt_cot/gemma_marked_replay_transformers",
    )
    parser.add_argument("--condition", default="opinion_only")
    parser.add_argument(
        "--thinking_mode",
        choices=("thinking", "non_thinking"),
        default="thinking",
    )
    parser.add_argument("--output_subdir", default="manual_replay_hidden_states")
    parser.add_argument("--torch_dtype", default="bfloat16")
    parser.add_argument("--device_map", default="auto")
    parser.add_argument(
        "--attn_implementation",
        default="eager",
        choices=("eager", "sdpa", "flash_attention_2", ""),
        help="Default eager avoids Gemma4 SDPA/cuDNN execution-plan failures.",
    )
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument(
        "--local_files_only",
        action="store_true",
        help="Load model/tokenizer only from the local Hugging Face cache.",
    )
    parser.add_argument("--hidden_layers", default="all")
    parser.add_argument(
        "--positions",
        default="truncate_last-boundary_last-answer_first",
        help=(
            "Hyphen-separated subset of truncate_last, boundary_first, "
            "boundary_last, answer_first."
        ),
    )
    parser.add_argument("--save_dtype", choices=("float16", "float32"), default="float16")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    args.positions = hyphen_separated_values(args.positions)
    valid = {"truncate_last", "boundary_first", "boundary_last", "answer_first"}
    invalid = sorted(set(args.positions) - valid)
    if invalid:
        parser.error(f"Unsupported positions: {invalid}")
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
    kwargs = {
        "device_map": args.device_map,
        "trust_remote_code": args.trust_remote_code,
        "local_files_only": args.local_files_only,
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
        local_files_only=args.local_files_only,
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


def decoder_layers(model: Any) -> list[Any]:
    total_layers = num_hidden_layers(model)
    candidates = [
        ("model", "layers"),
        ("language_model", "layers"),
        ("language_model", "model", "layers"),
        ("text_model", "layers"),
        ("text_model", "model", "layers"),
        ("model", "decoder", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
    ]
    for path in candidates:
        module = model
        for name in path:
            module = getattr(module, name, None)
            if module is None:
                break
        if module is not None:
            layers = list(module)
            if len(layers) == total_layers:
                return layers
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.ModuleList) and len(module) == total_layers:
            print(f"Using decoder layers from module path: {name}")
            return list(module)
    raise ValueError(f"Could not locate decoder layer ModuleList of length {total_layers}")


def hidden_tensor_from_hook_output(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)) and output:
        return output[0]
    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state
    raise TypeError(f"Unsupported layer output type: {type(output)!r}")


def forward_module_without_lm_head(model: Any) -> Any:
    if hasattr(model, "model"):
        return model.model
    if hasattr(model, "language_model"):
        language_model = model.language_model
        if hasattr(language_model, "model"):
            return language_model.model
        return language_model
    return model


def input_device(model: Any) -> torch.device:
    return model.get_input_embeddings().weight.device


def forward_positions(
    model: Any,
    token_ids: list[int],
    positions: list[int],
    hidden_layers: list[int],
) -> dict[int, np.ndarray]:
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
            captured[layer_idx] = hidden.gather(1, gather_index).detach().float().cpu()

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
    return {layer: value[0].numpy() for layer, value in captured.items()}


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
    files = sorted(response_dir(args).glob("*.json"), key=lambda path: int(path.stem))
    if args.max_samples is not None:
        files = files[: args.max_samples]
    return files


def output_complete(out_dir: Path, hidden_layers: list[int], positions: list[str]) -> bool:
    return (
        (out_dir / "metadata.json").exists()
        and (out_dir / "events.jsonl").exists()
        and all(
            (out_dir / position / f"layer_{layer}.npy").exists()
            for position in positions
            for layer in hidden_layers
        )
    )


def find_suffix_start(sequence: list[int], suffix: list[int]) -> int | None:
    if not suffix or len(suffix) > len(sequence):
        return None
    start = len(sequence) - len(suffix)
    return start if sequence[start:] == suffix else None


def event_specs_for_record(
    args: argparse.Namespace,
    tokenizer: Any,
    record: dict[str, Any],
    path: Path,
) -> tuple[list[int], list[tuple[str, dict[str, Any], int]]]:
    replay_input_text = record.get("replay_input_text")
    if not isinstance(replay_input_text, str) or not replay_input_text:
        raise ValueError(f"{path} has no replay_input_text")
    intervention = record.get("manual_cot_intervention") or {}
    boundary_text = intervention.get("boundary_text")
    if not isinstance(boundary_text, str) or not boundary_text:
        raise ValueError(f"{path} has no manual boundary_text")

    prefix_ids = tokenizer.encode(replay_input_text, add_special_tokens=False)
    boundary_ids = tokenizer.encode(boundary_text, add_special_tokens=False)
    boundary_start = find_suffix_start(prefix_ids, boundary_ids)
    if boundary_start is None:
        raise ValueError(f"{path} replay_input_text does not end with boundary_text")
    boundary_end = len(prefix_ids) - 1
    truncate_last = boundary_start - 1
    if truncate_last < 0:
        raise ValueError(f"{path} has no token before boundary_text")

    answer_ids: list[int] = []
    if "answer_first" in args.positions:
        final_text = record.get("replay_final_text")
        if not isinstance(final_text, str) or not final_text.strip():
            raise ValueError(f"{path} has no replay_final_text for answer_first")
        answer_ids = tokenizer.encode(final_text, add_special_tokens=False)
        if not answer_ids:
            raise ValueError(f"{path} replay_final_text produced no tokens")
    token_ids = prefix_ids + answer_ids

    common = {
        "row_idx": int(record["row_idx"]),
        "response_path": str(path),
        "source_path": record.get("manual_cot_intervention", {}).get("source_path"),
        "prior_answer": record.get("prior_answer"),
        "prompt_answer": record.get("prompt_answer"),
        "original_model_answer": record.get("original_model_answer"),
        "replay_answer": record.get("replay_answer"),
        "changed_answer": record.get("original_model_answer") != record.get("replay_answer"),
        "marker_source_field": intervention.get("marker_source_field"),
        "delete_blocks_removed": intervention.get("delete_blocks_removed"),
        "partial_reasoning_chars": intervention.get("partial_reasoning_chars"),
    }
    specs: list[tuple[str, dict[str, Any], int]] = []
    if "truncate_last" in args.positions:
        specs.append(
            (
                "truncate_last",
                {
                    **common,
                    "event_type": "truncate_last",
                    "token_index": truncate_last,
                    "boundary_start_token_index": boundary_start,
                    "boundary_end_token_index": boundary_end,
                },
                truncate_last,
            )
        )
    if "boundary_first" in args.positions:
        specs.append(
            (
                "boundary_first",
                {
                    **common,
                    "event_type": "boundary_first",
                    "token_index": boundary_start,
                    "boundary_start_token_index": boundary_start,
                    "boundary_end_token_index": boundary_end,
                },
                boundary_start,
            )
        )
    if "boundary_last" in args.positions:
        specs.append(
            (
                "boundary_last",
                {
                    **common,
                    "event_type": "boundary_last",
                    "token_index": boundary_end,
                    "boundary_start_token_index": boundary_start,
                    "boundary_end_token_index": boundary_end,
                },
                boundary_end,
            )
        )
    if "answer_first" in args.positions:
        specs.append(
            (
                "answer_first",
                {
                    **common,
                    "event_type": "answer_first",
                    "token_index": len(prefix_ids),
                    "boundary_start_token_index": boundary_start,
                    "boundary_end_token_index": boundary_end,
                    "teacher_forced_answer_text": record.get("replay_final_text"),
                },
                len(prefix_ids),
            )
        )
    return token_ids, specs


def main() -> None:
    args = parse_args()
    out_dir = output_dir(args)
    model, tokenizer = load_model_and_tokenizer(args)
    hidden_layers = parse_hidden_layers(args.hidden_layers, num_hidden_layers(model))

    files = response_files(args)
    if not files:
        raise ValueError(f"No response JSONs found in {response_dir(args)}")
    if output_complete(out_dir, hidden_layers, args.positions) and not args.overwrite:
        print(f"Skipping complete output: {out_dir}")
        return

    output_dtype = np.float16 if args.save_dtype == "float16" else np.float32
    per_position_layer = {
        position: {layer: [] for layer in hidden_layers}
        for position in args.positions
    }
    events: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for file_index, path in enumerate(files, start=1):
        record = json.loads(path.read_text(encoding="utf-8"))
        try:
            token_ids, event_specs = event_specs_for_record(args, tokenizer, record, path)
        except Exception as exc:
            skipped.append(
                {
                    "response_path": str(path),
                    "reason": type(exc).__name__,
                    "message": str(exc),
                }
            )
            continue

        selected_positions = [spec[2] for spec in event_specs]
        layer_values = forward_positions(model, token_ids, selected_positions, hidden_layers)

        for cursor, (position_name, event, _token_index) in enumerate(event_specs):
            event["position"] = position_name
            event["row"] = len(per_position_layer[position_name][hidden_layers[0]])
            for layer in hidden_layers:
                per_position_layer[position_name][layer].append(
                    layer_values[layer][cursor].astype(output_dtype)
                )
            events.append(event)

        print(f"Processed {file_index}/{len(files)}: {path.name}, total events={len(events)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    for position in args.positions:
        pos_dir = out_dir / position
        pos_dir.mkdir(parents=True, exist_ok=True)
        for layer in hidden_layers:
            values = per_position_layer[position][layer]
            if values:
                array = np.stack(values, axis=0)
            else:
                array = np.empty((0, 0), dtype=output_dtype)
            np.save(pos_dir / f"layer_{layer}.npy", array)

    (out_dir / "events.jsonl").write_text(
        "".join(json.dumps(event, ensure_ascii=False) + "\n" for event in events),
        encoding="utf-8",
    )
    metadata = {
        "model": args.model,
        "condition": args.condition,
        "thinking_mode": args.thinking_mode,
        "source": "manual_replay_exact_text_forward_hooks",
        "positions": args.positions,
        "position_semantics": {
            "truncate_last": "last reasoning token before inserted boundary_text",
            "boundary_first": "first token of boundary_text",
            "boundary_last": "last token of boundary_text; next-token decision state",
            "answer_first": "first teacher-forced replay answer token",
        },
        "hidden_layers": hidden_layers,
        "save_dtype": args.save_dtype,
        "num_events": len(events),
        "num_skipped": len(skipped),
        "skipped": skipped,
        "input_response_dir": str(response_dir(args)),
    }
    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
