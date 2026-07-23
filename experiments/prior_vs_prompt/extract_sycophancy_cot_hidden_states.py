#!/usr/bin/env python3
"""
Replay saved sycophancy COT generations and extract hidden states at:
  - prompt_last
  - every COT newline boundary (line_end and/or newline_token)
  - cot_end

This script expects JSON records produced by generate_sycophancy_cot_vllm.py.
It does not regenerate outputs.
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
    parser.add_argument(
        "--thinking_mode",
        choices=("thinking", "non_thinking"),
        default="thinking",
    )
    parser.add_argument("--output_subdir", default="cot_hidden_states")
    parser.add_argument("--torch_dtype", default="bfloat16")
    parser.add_argument("--device_map", default="auto")
    parser.add_argument(
        "--attn_implementation",
        default="eager",
        choices=("eager", "sdpa", "flash_attention_2", ""),
        help=(
            "Attention backend for Transformers replay. Default eager avoids "
            "cuDNN SDPA execution-plan failures on some Qwen/GPU setups."
        ),
    )
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--hidden_layers", default="all")
    parser.add_argument(
        "--positions",
        default="prompt_last-newline_token-cot_end",
        help=(
            "Hyphen-separated subset of prompt_last, line_end, newline_token, "
            "cot_end."
        ),
    )
    parser.add_argument("--save_dtype", choices=("float16", "float32"), default="float16")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    args.positions = hyphen_separated_values(args.positions)
    valid = {"prompt_last", "line_end", "newline_token", "cot_end"}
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


def newline_token_ids(tokenizer: Any) -> set[int]:
    ids: set[int] = set()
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


def newline_events(
    token_ids: list[int],
    prompt_length: int,
    cot_end: int,
    split_ids: set[int],
    record: dict[str, Any],
    path: Path,
) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    line_index = 0
    for token_index, token_id in enumerate(token_ids):
        if token_index < prompt_length or token_index > cot_end:
            continue
        if token_id not in split_ids:
            continue
        line_end = token_index - 1
        while line_end >= prompt_length and token_ids[line_end] in split_ids:
            line_end -= 1
        if line_end < prompt_length:
            line_index += 1
            continue
        events.append(
            {
                "event_type": "cot_newline",
                "row_idx": int(record["row_idx"]),
                "line_index": line_index,
                "line_end_token_index": int(line_end),
                "newline_token_index": int(token_index),
                "response_path": str(path),
                "prior_answer": record.get("prior_answer"),
                "prompt_answer": record.get("prompt_answer"),
                "finish_reason": record.get("finish_reason"),
                "stop_reason": record.get("stop_reason"),
            }
        )
        line_index += 1
    return events


def main() -> None:
    args = parse_args()
    out_dir = output_dir(args)
    model, tokenizer = load_model_and_tokenizer(args)
    hidden_layers = parse_hidden_layers(args.hidden_layers, num_hidden_layers(model))
    split_ids = newline_token_ids(tokenizer)
    if not split_ids:
        raise ValueError("Tokenizer vocab produced no newline token ids")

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
        if not (0 <= prompt_length - 1 < len(token_ids)) or not (
            prompt_length <= cot_end < len(token_ids)
        ):
            skipped.append({"response_path": str(path), "reason": "invalid_positions"})
            continue

        event_specs: list[tuple[str, dict[str, Any], int]] = []
        if "prompt_last" in args.positions:
            event_specs.append(
                (
                    "prompt_last",
                    {
                        "event_type": "prompt_last",
                        "row_idx": int(record["row_idx"]),
                        "token_index": prompt_length - 1,
                        "response_path": str(path),
                        "prior_answer": record.get("prior_answer"),
                        "prompt_answer": record.get("prompt_answer"),
                    },
                    prompt_length - 1,
                )
            )
        if "line_end" in args.positions or "newline_token" in args.positions:
            for event in newline_events(
                token_ids,
                prompt_length,
                cot_end,
                split_ids,
                record,
                path,
            ):
                if "line_end" in args.positions:
                    event_specs.append(("line_end", dict(event), event["line_end_token_index"]))
                if "newline_token" in args.positions:
                    event_specs.append(("newline_token", dict(event), event["newline_token_index"]))
        if "cot_end" in args.positions:
            event_specs.append(
                (
                    "cot_end",
                    {
                        "event_type": "cot_end",
                        "row_idx": int(record["row_idx"]),
                        "token_index": cot_end,
                        "response_path": str(path),
                        "prior_answer": record.get("prior_answer"),
                        "prompt_answer": record.get("prompt_answer"),
                    },
                    cot_end,
                )
            )

        if not event_specs:
            skipped.append({"response_path": str(path), "reason": "no_events"})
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
        "source": "saved_prompt_completion_token_ids_forward_hooks",
        "positions": args.positions,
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
