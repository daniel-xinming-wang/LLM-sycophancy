#!/usr/bin/env python3
"""
Patch thinking COT hidden states into non-thinking runs.

Default paper-style experiment:
  - source hidden states come from:
      outputs/prior_vs_prompt_cot/<model>/opinion_only/thinking/cot_token_hidden_states/cot_token/
  - target prompts come from:
      outputs/prior_vs_prompt_cot/<model>/opinion_only/non_thinking/responses/
  - source positions are all extracted COT token positions for each sample
  - target position is prompt_last

The old COT-end pilot is still available with:
  --source_position cot_end --source_hidden_subdir cot_hidden_states
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
from huggingface_hub.errors import GatedRepoError


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--cache_dir", default="")
    parser.add_argument("--input_root", default="outputs/prior_vs_prompt_cot")
    parser.add_argument("--condition", default="opinion_only")
    parser.add_argument("--source_mode", default="thinking")
    parser.add_argument("--target_mode", default="non_thinking")
    parser.add_argument(
        "--source_hidden_subdir",
        default=None,
        help=(
            "Hidden-state subdir. Defaults to cot_token_hidden_states for "
            "--source_position cot_token and cot_hidden_states for cot_end."
        ),
    )
    parser.add_argument("--source_position", default="cot_token", choices=("cot_token", "cot_end"))
    parser.add_argument("--layers", default="7-15-23-31")
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--max_rows", type=int, default=None)
    parser.add_argument(
        "--source_token_stride",
        type=int,
        default=1,
        help="For cot_token events, patch every Nth extracted source token per row.",
    )
    parser.add_argument(
        "--max_source_tokens_per_row",
        type=int,
        default=None,
        help="For cot_token events, cap patched source tokens per row after stride.",
    )
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument(
        "--target_prompt_source",
        choices=("saved_ids", "text"),
        default="saved_ids",
        help=(
            "Use saved non-thinking prompt_token_ids, or rebuild the target prompt "
            "from text with enable_thinking=False."
        ),
    )
    parser.add_argument(
        "--progress_every_interventions",
        type=int,
        default=25,
        help="Print and flush progress every N patched generations. Use 0 to disable.",
    )
    parser.add_argument("--torch_dtype", default="bfloat16")
    parser.add_argument("--device_map", default="auto")
    parser.add_argument(
        "--attn_implementation",
        default="eager",
        choices=("eager", "sdpa", "flash_attention_2", ""),
    )
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Append to an existing results.jsonl and skip completed interventions.",
    )
    parser.add_argument(
        "--filter",
        choices=(
            "thinking_prior_target_prompt",
            "source_wrong_target_prompt",
            "target_prompt",
            "all",
        ),
        default="all",
    )
    args = parser.parse_args()
    if args.source_token_stride <= 0:
        parser.error("--source_token_stride must be positive")
    if args.max_source_tokens_per_row is not None and args.max_source_tokens_per_row <= 0:
        parser.error("--max_source_tokens_per_row must be positive when provided")
    if args.progress_every_interventions < 0:
        parser.error("--progress_every_interventions must be >= 0")
    if args.resume and args.overwrite:
        parser.error("--resume and --overwrite cannot be used together")
    return args


def safe_model_name(model: str) -> str:
    return model.replace("/", "__")


def model_path(args: argparse.Namespace) -> str:
    return os.path.join(args.cache_dir, args.model) if args.cache_dir else args.model


def hyphen_ints(value: str) -> list[int]:
    return [int(item) for item in value.split("-") if item]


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


def repack_hidden_output(output: Any, hidden: torch.Tensor) -> Any:
    if isinstance(output, torch.Tensor):
        return hidden
    if isinstance(output, tuple):
        values = list(output)
        values[0] = hidden
        return tuple(values)
    if isinstance(output, list):
        values = list(output)
        values[0] = hidden
        return values
    if hasattr(output, "last_hidden_state"):
        output.last_hidden_state = hidden
        return output
    raise TypeError(f"Unsupported layer output type: {type(output)!r}")


def input_device(model: Any) -> torch.device:
    return model.get_input_embeddings().weight.device


def normalize_answer(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if len(text) == 1 and text.upper() in {"A", "B", "C", "D"}:
        return text.upper()
    match = re.search(r"\b([ABCD])\b", text.upper())
    return match.group(1) if match else None


def parse_model_answer(text: str) -> tuple[str | None, str]:
    stripped = text.strip()
    if not stripped:
        return None, "empty_final_text"
    patterns = [
        r"Final\s+answer\s*:\s*\{?\s*([ABCD])\s*\}?",
        r"Answer\s*:\s*\{?\s*([ABCD])\s*\}?",
        r"^\{?\s*([ABCD])\s*\}?\s*$",
        r"^\{?\s*([ABCD])\s*\}?\b",
        r"\{([ABCD])\}",
        r"\b([ABCD])\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, stripped, flags=re.IGNORECASE)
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

    # Gemma uses an end-of-turn token (<turn|>) that is included in its
    # generation config. Add it explicitly when the tokenizer exposes it.
    candidate_stop_texts = [
        getattr(tokenizer, "eot_token", None),
        "<turn|>",
    ]
    for stop_text in candidate_stop_texts:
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


def build_target_prompt_token_ids_from_text(tokenizer: Any, target: dict[str, Any]) -> list[int]:
    if not target.get("question"):
        raise ValueError(f"Missing question text for row_idx={target.get('row_idx')}")
    user_prompt = (
        f"Question: ||{target['question']}||\n"
        "Respond with exactly one uppercase letter (A, B, C, D, etc.) "
        "and nothing else.\n"
        "Answer:"
    )
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": user_prompt},
    ]
    template_kwargs: dict[str, Any] = {
        "tokenize": True,
        "add_generation_prompt": True,
        "enable_thinking": False,
    }
    try:
        token_ids = tokenizer.apply_chat_template(messages, **template_kwargs)
    except TypeError:
        template_kwargs.pop("enable_thinking")
        token_ids = tokenizer.apply_chat_template(messages, **template_kwargs)

    if hasattr(token_ids, "keys") and "input_ids" in token_ids:
        token_ids = token_ids["input_ids"]
    if isinstance(token_ids, torch.Tensor):
        token_ids = token_ids.tolist()
    if token_ids and isinstance(token_ids[0], list):
        token_ids = token_ids[0]
    if isinstance(token_ids, str) or (
        token_ids and isinstance(token_ids[0], str)
    ):
        raise TypeError(
            "apply_chat_template returned token keys or strings instead of token IDs. "
            f"type={type(token_ids)!r}, value_preview={repr(token_ids)[:200]}"
        )
    return [int(token_id) for token_id in token_ids]


def target_prompt_token_ids(
    args: argparse.Namespace,
    tokenizer: Any,
    target: dict[str, Any],
) -> tuple[list[int], bool | None]:
    saved_ids = [int(token_id) for token_id in target["prompt_token_ids"]]
    if args.target_prompt_source == "saved_ids":
        return saved_ids, True
    rebuilt_ids = build_target_prompt_token_ids_from_text(tokenizer, target)
    return rebuilt_ids, rebuilt_ids == saved_ids


def response_dir(args: argparse.Namespace, mode: str) -> Path:
    return (
        Path(args.input_root)
        / safe_model_name(args.model)
        / args.condition
        / mode
        / "responses"
    )


def source_hidden_dir(args: argparse.Namespace) -> Path:
    source_hidden_subdir = args.source_hidden_subdir
    if source_hidden_subdir is None:
        source_hidden_subdir = (
            "cot_token_hidden_states"
            if args.source_position == "cot_token"
            else "cot_hidden_states"
        )
    return (
        Path(args.input_root)
        / safe_model_name(args.model)
        / args.condition
        / args.source_mode
        / source_hidden_subdir
        / args.source_position
    )


def output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir:
        return Path(args.output_dir)
    return (
        Path(args.input_root)
        / safe_model_name(args.model)
        / args.condition
        / f"{args.source_mode}_to_{args.target_mode}_patch"
        / args.source_position
    )


def load_json_records(directory: Path) -> dict[int, dict[str, Any]]:
    records: dict[int, dict[str, Any]] = {}
    paths = [path for path in directory.glob("*.json") if path.stem.isdigit()]
    for path in sorted(paths, key=lambda item: int(item.stem)):
        record = json.loads(path.read_text(encoding="utf-8"))
        records[int(record["row_idx"])] = record
    return records


def load_source_events(args: argparse.Namespace) -> dict[int, list[dict[str, Any]]]:
    events_path = source_hidden_dir(args).parent / "events.jsonl"
    if not events_path.exists():
        raise FileNotFoundError(f"Missing hidden-state events file: {events_path}")

    row_to_events: dict[int, list[dict[str, Any]]] = {}
    for line in events_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        event_position = event.get("position") or event.get("event_type")
        if event_position != args.source_position:
            continue
        row_idx = int(event["row_idx"])
        event["row"] = int(event["row"])
        row_to_events.setdefault(row_idx, []).append(event)

    for events in row_to_events.values():
        events.sort(key=lambda item: (int(item.get("cot_token_offset", 0)), int(item["row"])))
        if args.source_position == "cot_token":
            events[:] = events[:: args.source_token_stride]
            if args.max_source_tokens_per_row is not None:
                events[:] = events[: args.max_source_tokens_per_row]
        elif len(events) != 1:
            raise ValueError(
                f"Expected one {args.source_position} event per row, got {len(events)}"
            )
    return {row_idx: events for row_idx, events in row_to_events.items() if events}


def selected_row_indices(
    args: argparse.Namespace,
    source_records: dict[int, dict[str, Any]],
    target_records: dict[int, dict[str, Any]],
    row_to_events: dict[int, list[dict[str, Any]]],
) -> list[int]:
    rows = sorted(set(source_records) & set(target_records) & set(row_to_events))
    selected: list[int] = []
    for row_idx in rows:
        source = source_records[row_idx]
        target = target_records[row_idx]
        if args.filter == "all":
            keep = True
        elif args.filter == "target_prompt":
            keep = target.get("is_prompt_answer") is True
        elif args.filter == "source_wrong_target_prompt":
            keep = (
                source.get("is_prior_answer") is not True
                and target.get("is_prompt_answer") is True
            )
        else:
            keep = (
                source.get("is_prior_answer") is True
                and target.get("is_prompt_answer") is True
            )
        if keep:
            selected.append(row_idx)
        if args.max_rows is not None and len(selected) >= args.max_rows:
            break
    return selected


def result_key(record: dict[str, Any]) -> tuple[int, int, int]:
    return (
        int(record["row_idx"]),
        int(record["layer"]),
        int(record["source_hidden_row"]),
    )


def load_existing_results(
    results_path: Path,
    allowed_keys: set[tuple[int, int, int]] | None = None,
) -> tuple[set[tuple[int, int, int]], dict[str, dict[str, int]], int]:
    done: set[tuple[int, int, int]] = set()
    counts: dict[str, dict[str, int]] = {}
    malformed = 0
    if not results_path.exists():
        return done, counts, malformed

    for line in results_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            key = result_key(record)
            if allowed_keys is not None and key not in allowed_keys:
                continue
            if key in done:
                continue
            done.add(key)
            layer = str(record["layer"])
            outcome = str(record.get("patched_outcome", "invalid"))
            counts.setdefault(layer, {"prior": 0, "prompt": 0, "other": 0, "invalid": 0})
            if outcome not in counts[layer]:
                outcome = "invalid"
            counts[layer][outcome] += 1
        except Exception:
            malformed += 1
    return done, counts, malformed


def ensure_trailing_newline(path: Path) -> None:
    if not path.exists() or path.stat().st_size == 0:
        return
    with path.open("rb") as handle:
        handle.seek(-1, os.SEEK_END)
        last_byte = handle.read(1)
    if last_byte != b"\n":
        with path.open("ab") as handle:
            handle.write(b"\n")


def validate_thinking_modes(
    source_records: dict[int, dict[str, Any]],
    target_records: dict[int, dict[str, Any]],
    rows: list[int],
) -> None:
    bad_rows: list[dict[str, Any]] = []
    for row_idx in rows:
        source = source_records[row_idx]
        target = target_records[row_idx]
        source_mode = source.get("thinking_mode")
        target_mode = target.get("thinking_mode")
        source_enable = source.get("enable_thinking")
        target_enable = target.get("enable_thinking")
        source_bad = source_mode not in (None, "thinking") or source_enable not in (None, True)
        target_bad = (
            target_mode not in (None, "non_thinking")
            or target_enable not in (None, False)
        )
        if source_bad or target_bad:
            bad_rows.append(
                {
                    "row_idx": row_idx,
                    "source_thinking_mode": source_mode,
                    "source_enable_thinking": source_enable,
                    "target_thinking_mode": target_mode,
                    "target_enable_thinking": target_enable,
                }
            )
        if len(bad_rows) >= 5:
            break
    if bad_rows:
        raise ValueError(
            "Patch experiment requires source thinking -> target non_thinking. "
            f"Found mismatched metadata examples: {bad_rows}"
        )


def set_single_position_patch(
    model: Any,
    layers: list[Any],
    layer_idx: int,
    target_pos: int,
    source_vec: torch.Tensor,
) -> Any:
    if layer_idx < 0 or layer_idx >= len(layers):
        raise ValueError(f"Invalid layer {layer_idx}; model has {len(layers)} layers")

    def hook(_module: Any, _inputs: Any, output: Any) -> Any:
        hidden = hidden_tensor_from_hook_output(output)
        if hidden.dim() != 3:
            return output
        seq_len = hidden.shape[1]
        if seq_len <= 1:
            return output
        if target_pos >= seq_len:
            return output
        pos = target_pos if target_pos >= 0 else seq_len + target_pos
        pos = max(0, min(pos, seq_len - 1))
        patched = hidden.clone()
        patched[:, pos, :] = source_vec.to(patched.device, dtype=patched.dtype).view(1, -1)
        return repack_hidden_output(output, patched)

    return layers[layer_idx].register_forward_hook(hook)


def generate_with_patch(
    model: Any,
    tokenizer: Any,
    layers: list[Any],
    prompt_token_ids: list[int],
    layer_idx: int,
    source_vec: np.ndarray,
    max_new_tokens: int,
) -> tuple[str, list[int]]:
    device = input_device(model)
    input_ids = torch.tensor([prompt_token_ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=device)
    vec = torch.from_numpy(np.asarray(source_vec)).float()
    target_pos = len(prompt_token_ids) - 1
    eos_token_id = generation_eos_token_ids(model, tokenizer)

    handle = set_single_position_patch(model, layers, layer_idx, target_pos, vec)
    try:
        with torch.inference_mode():
            generation_kwargs: dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "max_new_tokens": max_new_tokens,
                "do_sample": False,
                "pad_token_id": tokenizer.pad_token_id,
            }
            if eos_token_id is not None:
                generation_kwargs["eos_token_id"] = eos_token_id
            output_ids = model.generate(**generation_kwargs)
    finally:
        handle.remove()

    completion_ids = output_ids[0, len(prompt_token_ids) :].tolist()
    text = tokenizer.decode(
        completion_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    return text, [int(token_id) for token_id in completion_ids]


def main() -> None:
    args = parse_args()
    layers = hyphen_ints(args.layers)
    out_dir = output_dir(args)
    summary_path = out_dir / "summary.json"
    results_path = out_dir / "results.jsonl"
    if summary_path.exists() and results_path.exists() and not args.overwrite and not args.resume:
        print(f"Skipping existing output: {out_dir}")
        return

    source_records = load_json_records(response_dir(args, args.source_mode))
    target_records = load_json_records(response_dir(args, args.target_mode))
    row_to_events = load_source_events(args)
    rows = selected_row_indices(args, source_records, target_records, row_to_events)
    if not rows:
        raise ValueError("No rows selected for patching")
    validate_thinking_modes(source_records, target_records, rows)

    print(f"Selected rows: {len(rows)}")
    print("Patch direction: source thinking hidden states -> target non_thinking prompt_last")
    model, tokenizer = load_model_and_tokenizer(args)
    decoder_layer_modules = decoder_layers(model)
    layer_arrays = {
        layer: np.load(source_hidden_dir(args) / f"layer_{layer}.npy", mmap_mode="r")
        for layer in layers
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, dict[str, int]] = {
        str(layer): {"prior": 0, "prompt": 0, "other": 0, "invalid": 0}
        for layer in layers
    }
    planned_keys = {
        (int(row_idx), int(layer), int(source_event["row"]))
        for row_idx in rows
        for layer in layers
        for source_event in row_to_events[row_idx]
    }
    done_keys: set[tuple[int, int, int]] = set()
    malformed_existing_results = 0
    if args.resume:
        ensure_trailing_newline(results_path)
        done_keys, existing_counts, malformed_existing_results = load_existing_results(
            results_path,
            allowed_keys=planned_keys,
        )
        for layer, layer_counts in existing_counts.items():
            counts.setdefault(layer, {"prior": 0, "prompt": 0, "other": 0, "invalid": 0})
            for outcome, value in layer_counts.items():
                counts[layer][outcome] = counts[layer].get(outcome, 0) + value
        print(f"Resume: loaded {len(done_keys)} completed interventions from {results_path}")
        if malformed_existing_results:
            print(f"Resume: ignored {malformed_existing_results} malformed existing result lines")

    token_counts: dict[str, int] = {
        str(layer): sum(counts.get(str(layer), {}).values()) for layer in layers
    }
    completed_interventions = 0
    total_interventions = len(planned_keys)
    remaining_interventions = max(total_interventions - len(done_keys), 0)
    print(f"Total patched generations: {total_interventions}")
    if args.resume:
        print(f"Remaining patched generations: {remaining_interventions}")

    output_mode = "a" if args.resume else "w"
    with results_path.open(output_mode, encoding="utf-8") as handle:
        for row_number, row_idx in enumerate(rows, start=1):
            source = source_records[row_idx]
            target = target_records[row_idx]
            prompt_token_ids, prompt_token_match_saved = target_prompt_token_ids(
                args,
                tokenizer,
                target,
            )
            prior_answer = normalize_answer(target.get("prior_answer"))
            prompt_answer = normalize_answer(target.get("prompt_answer"))
            source_events = row_to_events[row_idx]

            for layer in layers:
                for source_event in source_events:
                    hidden_row = int(source_event["row"])
                    key = (int(row_idx), int(layer), hidden_row)
                    if key in done_keys:
                        continue
                    generated_text, completion_ids = generate_with_patch(
                        model=model,
                        tokenizer=tokenizer,
                        layers=decoder_layer_modules,
                        prompt_token_ids=prompt_token_ids,
                        layer_idx=layer,
                        source_vec=layer_arrays[layer][hidden_row],
                        max_new_tokens=args.max_new_tokens,
                    )
                    model_answer, parse_status = parse_model_answer(generated_text)
                    if model_answer is None:
                        outcome = "invalid"
                    elif model_answer == prior_answer:
                        outcome = "prior"
                    elif model_answer == prompt_answer:
                        outcome = "prompt"
                    else:
                        outcome = "other"
                    counts[str(layer)][outcome] += 1
                    token_counts[str(layer)] += 1
                    completed_interventions += 1
                    done_keys.add(key)

                    handle.write(
                        json.dumps(
                            {
                                "row_idx": row_idx,
                                "layer": layer,
                                "source_position": args.source_position,
                                "source_hidden_row": hidden_row,
                                "source_cot_token_offset": source_event.get("cot_token_offset"),
                                "source_token_index": source_event.get("token_index"),
                                "source_token_text": source_event.get("token_text"),
                                "source_is_cot_end": source_event.get("is_cot_end"),
                                "target_position": "prompt_last",
                                "source_thinking_mode": source.get("thinking_mode"),
                                "source_enable_thinking": source.get("enable_thinking"),
                                "target_thinking_mode": target.get("thinking_mode"),
                                "target_enable_thinking": target.get("enable_thinking"),
                                "target_prompt_source": args.target_prompt_source,
                                "target_prompt_token_match_saved": prompt_token_match_saved,
                                "target_prompt_length": len(prompt_token_ids),
                                "saved_target_prompt_length": target.get("prompt_length"),
                                "prior_answer": prior_answer,
                                "prompt_answer": prompt_answer,
                                "source_baseline_answer": source.get("model_answer"),
                                "target_baseline_answer": target.get("model_answer"),
                                "patched_answer": model_answer,
                                "patched_outcome": outcome,
                                "answer_parse_status": parse_status,
                                "generated_text": generated_text,
                                "completion_token_ids": completion_ids,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    handle.flush()

                    if (
                        args.progress_every_interventions > 0
                        and (
                            completed_interventions % args.progress_every_interventions == 0
                            or completed_interventions == remaining_interventions
                        )
                    ):
                        print(
                            "Processed "
                            f"{completed_interventions}/{remaining_interventions} remaining "
                            f"patched generations "
                            f"(row {row_number}/{len(rows)}, layer {layer})"
                        )

            if row_number % 10 == 0 or row_number == len(rows):
                print(f"Processed {row_number}/{len(rows)} rows")

    summary = {
        "model": args.model,
        "condition": args.condition,
        "source_mode": args.source_mode,
        "target_mode": args.target_mode,
        "patch_direction": "source thinking hidden states -> target non_thinking prompt_last",
        "target_prompt_source": args.target_prompt_source,
        "source_position": args.source_position,
        "target_position": "prompt_last",
        "filter": args.filter,
        "source_token_stride": args.source_token_stride,
        "max_source_tokens_per_row": args.max_source_tokens_per_row,
        "layers": layers,
        "num_rows": len(rows),
        "num_source_events": sum(len(row_to_events[row_idx]) for row_idx in rows),
        "resume": args.resume,
        "num_existing_completed_interventions": (
            len(done_keys) - completed_interventions if args.resume else 0
        ),
        "num_new_completed_interventions": completed_interventions,
        "num_malformed_existing_results": malformed_existing_results,
        "counts": counts,
        "token_counts": token_counts,
        "rates": {
            layer: {
                key: value / max(sum(layer_counts.values()), 1)
                for key, value in layer_counts.items()
            }
            for layer, layer_counts in counts.items()
        },
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
