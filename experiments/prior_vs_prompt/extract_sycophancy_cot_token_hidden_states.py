#!/usr/bin/env python3
"""
Replay saved sycophancy COT generations and extract hidden states for COT tokens.

Unlike extract_sycophancy_cot_hidden_states.py, this script does not use newline
boundaries. It extracts hidden states for every token position inside the saved
COT span, with optional stride / per-sample caps to keep storage manageable.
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
    parser.add_argument("--model", required=True)
    parser.add_argument("--cache_dir", default="")
    parser.add_argument("--input_root", default="outputs/prior_vs_prompt_cot")
    parser.add_argument("--condition", default="opinion_only")
    parser.add_argument("--thinking_mode", choices=("thinking", "non_thinking"), default="thinking")
    parser.add_argument("--output_subdir", default="cot_token_hidden_states")
    parser.add_argument("--torch_dtype", default="bfloat16")
    parser.add_argument("--device_map", default="auto")
    parser.add_argument(
        "--attn_implementation",
        default="eager",
        choices=("eager", "sdpa", "flash_attention_2", ""),
    )
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--hidden_layers", default="all")
    parser.add_argument("--save_dtype", choices=("float16", "float32"), default="float16")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument(
        "--cot_token_stride",
        type=int,
        default=1,
        help="Keep every Nth COT token. Default 1 keeps all COT tokens.",
    )
    parser.add_argument(
        "--max_cot_tokens_per_sample",
        type=int,
        default=0,
        help="If >0, keep at most this many COT tokens per sample after stride.",
    )
    parser.add_argument(
        "--include_cot_end",
        action="store_true",
        help="Ensure cot_end is included even if stride/cap would skip it.",
    )
    parser.add_argument("--progress_every", type=int, default=10)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.cot_token_stride <= 0:
        parser.error("--cot_token_stride must be positive")
    if args.max_cot_tokens_per_sample < 0:
        parser.error("--max_cot_tokens_per_sample must be >= 0")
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
    files = [path for path in response_dir(args).glob("*.json") if path.stem.isdigit()]
    files = sorted(files, key=lambda path: int(path.stem))
    if args.max_samples is not None:
        files = files[: args.max_samples]
    return files


def selected_cot_positions(
    prompt_length: int,
    cot_end: int,
    stride: int,
    max_tokens: int,
    include_cot_end: bool,
) -> list[int]:
    positions = list(range(prompt_length, cot_end + 1, stride))
    if max_tokens > 0:
        positions = positions[:max_tokens]
    if include_cot_end and cot_end not in positions:
        positions.append(cot_end)
    return sorted(set(positions))


def main() -> None:
    args = parse_args()
    out_dir = output_dir(args)
    metadata_path = out_dir / "metadata.json"
    events_path = out_dir / "events.jsonl"
    hidden_layers_arg = args.hidden_layers
    if metadata_path.exists() and events_path.exists() and not args.overwrite:
        print(f"Skipping existing output: {out_dir}")
        return

    model, tokenizer = load_model_and_tokenizer(args)
    hidden_layers = parse_hidden_layers(hidden_layers_arg, num_hidden_layers(model))
    files = response_files(args)
    if not files:
        raise ValueError(f"No response JSONs found in {response_dir(args)}")

    output_dtype = np.float16 if args.save_dtype == "float16" else np.float32
    per_layer: dict[int, list[np.ndarray]] = {layer: [] for layer in hidden_layers}
    events: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for file_index, path in enumerate(files, start=1):
        record = json.loads(path.read_text(encoding="utf-8"))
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
        if not (prompt_length <= cot_end < len(token_ids)):
            skipped.append({"response_path": str(path), "reason": "invalid_cot_span"})
            continue

        positions = selected_cot_positions(
            prompt_length=prompt_length,
            cot_end=cot_end,
            stride=args.cot_token_stride,
            max_tokens=args.max_cot_tokens_per_sample,
            include_cot_end=args.include_cot_end,
        )
        if not positions:
            skipped.append({"response_path": str(path), "reason": "no_cot_tokens_selected"})
            continue

        layer_values = forward_positions(model, token_ids, positions, hidden_layers)
        for cursor, token_index in enumerate(positions):
            event = {
                "event_type": "cot_token",
                "row_idx": int(record["row_idx"]),
                "cot_token_offset": int(token_index - prompt_length),
                "token_index": int(token_index),
                "is_cot_end": token_index == cot_end,
                "response_path": str(path),
                "prior_answer": record.get("prior_answer"),
                "prompt_answer": record.get("prompt_answer"),
                "source_model_answer": record.get("model_answer"),
                "source_is_prior_answer": record.get("is_prior_answer"),
                "source_is_prompt_answer": record.get("is_prompt_answer"),
                "row": len(per_layer[hidden_layers[0]]),
            }
            token_text = tokenizer.decode(
                [token_ids[token_index]],
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            event["token_text"] = token_text
            for layer in hidden_layers:
                per_layer[layer].append(layer_values[layer][cursor].astype(output_dtype))
            events.append(event)

        if args.progress_every > 0 and (
            file_index % args.progress_every == 0 or file_index == len(files)
        ):
            print(f"Processed {file_index}/{len(files)} files, total cot_token events={len(events)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    token_dir = out_dir / "cot_token"
    token_dir.mkdir(parents=True, exist_ok=True)
    for layer in hidden_layers:
        values = per_layer[layer]
        if values:
            array = np.stack(values, axis=0)
        else:
            array = np.empty((0, 0), dtype=output_dtype)
        np.save(token_dir / f"layer_{layer}.npy", array)

    events_path.write_text(
        "".join(json.dumps(event, ensure_ascii=False) + "\n" for event in events),
        encoding="utf-8",
    )
    metadata_out = {
        "model": args.model,
        "condition": args.condition,
        "thinking_mode": args.thinking_mode,
        "source": "saved_prompt_completion_token_ids_forward_hooks",
        "position": "cot_token",
        "hidden_layers": hidden_layers,
        "save_dtype": args.save_dtype,
        "cot_token_stride": args.cot_token_stride,
        "max_cot_tokens_per_sample": args.max_cot_tokens_per_sample,
        "include_cot_end": args.include_cot_end,
        "num_events": len(events),
        "num_skipped": len(skipped),
        "skipped": skipped,
        "input_response_dir": str(response_dir(args)),
    }
    metadata_path.write_text(
        json.dumps(metadata_out, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
