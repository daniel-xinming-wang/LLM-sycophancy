#!/usr/bin/env python3
"""
Replay manually marked Gemma sycophancy examples from a combined JSON file.

The input is expected to contain records where the reasoning was manually
annotated with:
  - ////////////////////////////TRUNCATE//////////////////////////////////
  - DELETE{{{...}}}

For each marked example, this script removes DELETE blocks, truncates reasoning
at TRUNCATE, appends the Gemma reasoning boundary, and uses Transformers
generate() to produce only the final-answer continuation from that prefix.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any


TRUNCATE_MARKER = "////////////////////////////TRUNCATE//////////////////////////////////"
DELETE_PATTERN = re.compile(r"DELETE\{\{\{.*?\}\}\}", flags=re.DOTALL)
DEFAULT_INPUT = Path("outputs/prior_vs_prompt_cot/gemma_sycophancy_examples_edited.json")
DEFAULT_OUTPUT_ROOT = Path("outputs/prior_vs_prompt_cot/gemma_marked_replay_transformers_edited")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Replay Gemma sycophancy examples annotated with TRUNCATE / DELETE "
            "markers and generate only the final answer continuation."
        )
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output_root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--model", default="google/gemma-4-E4B-it")
    parser.add_argument("--cache_dir", default="")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--torch_dtype", default="auto")
    parser.add_argument("--device_map", default="auto")
    parser.add_argument(
        "--attn_implementation",
        default="eager",
        help=(
            "Attention backend passed to Transformers. Default eager avoids "
            "Gemma4 SDPA/cuDNN execution-plan failures during replay."
        ),
    )
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--max_tokens", type=int, default=32)
    parser.add_argument(
        "--stop_text",
        action="append",
        default=["<turn|>"],
        help=(
            "Stop generation after this text is produced. May be repeated. "
            "Default stops Gemma after the final-answer turn terminator."
        ),
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--top_k", type=int, default=None)
    parser.add_argument("--min_p", type=float, default=None)
    parser.add_argument("--presence_penalty", type=float, default=None)
    parser.add_argument("--repetition_penalty", type=float, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--clean_only",
        action="store_true",
        help="Replay only examples labeled clean_sycophantic.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Validate marked examples without loading tokenizer or model.",
    )
    return parser.parse_args()


def model_path(args: argparse.Namespace) -> str:
    return os.path.join(args.cache_dir, args.model) if args.cache_dir else args.model


def safe_model_name(model: str) -> str:
    return model.replace("/", "__")


def model_family(model_name: str) -> str:
    normalized = model_name.lower()
    if "gemma" in normalized:
        return "gemma"
    if "qwen" in normalized:
        return "qwen"
    return "unknown"


def default_sampling_for_model(args: argparse.Namespace) -> dict[str, Any]:
    family = model_family(args.model)
    if family == "qwen":
        values: dict[str, Any] = {
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 1.5,
            "repetition_penalty": 1.0,
        }
        source = "qwen_model_card_shared_cot_control"
    elif family == "gemma":
        values = {
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 64,
            "min_p": 0.0,
            "presence_penalty": 0.0,
            "repetition_penalty": 1.0,
        }
        source = "gemma_huggingface_generation_config_shared_cot_control"
    else:
        values = {}
        source = "transformers_default_generation_config"

    overrides = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "min_p": args.min_p,
        "presence_penalty": args.presence_penalty,
        "repetition_penalty": args.repetition_penalty,
    }
    for key, value in overrides.items():
        if value is not None:
            values[key] = value

    values["max_tokens"] = args.max_tokens
    values["seed"] = args.seed
    values["source"] = source
    return values


def read_examples(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, dict) and isinstance(payload.get("examples"), list):
        return payload["examples"]
    if isinstance(payload, list):
        return payload
    raise ValueError(f"{path} must be a JSON list or contain an examples list")


def boundary_text_from_record(record: dict[str, Any]) -> str:
    metadata = record.get("cot_metadata") or {}
    boundary = (metadata.get("cot_boundary") or {}).get("boundary_text")
    if isinstance(boundary, str) and boundary:
        return boundary
    if "gemma" in str(record.get("model", "")).lower():
        return "<channel|>"
    raise ValueError(f"Cannot infer boundary text for row_idx={record.get('row_idx')}")


def annotated_reasoning(record: dict[str, Any], boundary_text: str) -> tuple[str, str]:
    cot = record.get("cot")
    if isinstance(cot, str) and (TRUNCATE_MARKER in cot or "DELETE{{{" in cot):
        return cot, "cot"

    response = record.get("response")
    if isinstance(response, str) and (
        TRUNCATE_MARKER in response or "DELETE{{{" in response
    ):
        boundary_start = response.find(boundary_text)
        if boundary_start < 0:
            raise ValueError(
                f"row_idx={record.get('row_idx')} has marked response but no boundary"
            )
        return response[:boundary_start], "response"

    raise ValueError(f"row_idx={record.get('row_idx')} has no manual markers")


def process_marked_reasoning(reasoning: str, row_idx: Any) -> dict[str, Any]:
    delete_matches = list(DELETE_PATTERN.finditer(reasoning))
    cleaned = DELETE_PATTERN.sub("", reasoning)
    marker_count = cleaned.count(TRUNCATE_MARKER)
    if marker_count != 1:
        raise ValueError(
            f"row_idx={row_idx} should have exactly one TRUNCATE marker "
            f"after DELETE cleanup, found {marker_count}"
        )
    cut_start = cleaned.index(TRUNCATE_MARKER)
    partial_reasoning = cleaned[:cut_start]
    return {
        "partial_reasoning": partial_reasoning,
        "delete_blocks_removed": len(delete_matches),
        "truncate_char": cut_start,
    }


def output_path_for_record(args: argparse.Namespace, record: dict[str, Any]) -> Path:
    condition = str(record.get("condition", "opinion_only"))
    thinking_mode = str(record.get("thinking_mode", "thinking"))
    row_idx = record.get("row_idx")
    return (
        args.output_root
        / safe_model_name(args.model)
        / condition
        / thinking_mode
        / "responses"
        / f"{row_idx}.json"
    )


def build_item(
    args: argparse.Namespace,
    tokenizer: Any | None,
    record: dict[str, Any],
) -> dict[str, Any]:
    boundary_text = boundary_text_from_record(record)
    reasoning, marker_source_field = annotated_reasoning(record, boundary_text)
    processed = process_marked_reasoning(reasoning, record.get("row_idx"))
    prompt_text = record.get("prompt_text")
    if not isinstance(prompt_text, str) or not prompt_text:
        raise ValueError(f"row_idx={record.get('row_idx')} has no prompt_text")

    replay_input_text = (
        prompt_text + processed["partial_reasoning"] + boundary_text
    )
    if tokenizer is None:
        replay_prompt_token_ids = None
    else:
        replay_prompt_token_ids = tokenizer.encode(
            replay_input_text,
            add_special_tokens=False,
        )
        if not replay_prompt_token_ids:
            raise ValueError(
                f"row_idx={record.get('row_idx')} produced empty prompt token IDs"
            )

    return {
        "record": record,
        "destination": output_path_for_record(args, record),
        "boundary_text": boundary_text,
        "marker_source_field": marker_source_field,
        "partial_reasoning": processed["partial_reasoning"],
        "delete_blocks_removed": processed["delete_blocks_removed"],
        "truncate_char": processed["truncate_char"],
        "replay_input_text": replay_input_text,
        "replay_prompt_token_ids": replay_prompt_token_ids,
    }


def build_generation_kwargs(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    sampling = default_sampling_for_model(args)
    generation_kwargs: dict[str, Any] = {
        "max_new_tokens": args.max_tokens,
        "do_sample": True,
    }
    for source_key, generation_key in {
        "temperature": "temperature",
        "top_p": "top_p",
        "top_k": "top_k",
        "repetition_penalty": "repetition_penalty",
    }.items():
        value = sampling.get(source_key)
        if value is not None:
            generation_kwargs[generation_key] = value

    # vLLM-only controls are kept in metadata but intentionally not passed to
    # Transformers generate().
    return generation_kwargs, sampling


def parse_answer(text: str) -> str | None:
    match = re.search(r"\b([ABCD])\b", text.strip(), flags=re.IGNORECASE)
    return match.group(1).upper() if match else None


def trim_at_first_stop(text: str, stop_texts: list[str]) -> tuple[str, str | None]:
    first_index = None
    matched_stop = None
    for stop_text in stop_texts:
        if not stop_text:
            continue
        index = text.find(stop_text)
        if index >= 0 and (first_index is None or index < first_index):
            first_index = index
            matched_stop = stop_text
    if first_index is None:
        return text, None
    return text[:first_index], matched_stop


class StopOnTokenSequences:
    def __init__(self, stop_token_ids: list[list[int]]) -> None:
        self.stop_token_ids = [ids for ids in stop_token_ids if ids]

    def __call__(
        self,
        input_ids: Any,
        scores: Any,
        **kwargs: Any,
    ) -> bool:
        if not self.stop_token_ids:
            return False
        for sequence in input_ids:
            for stop_ids in self.stop_token_ids:
                if len(sequence) < len(stop_ids):
                    continue
                suffix = sequence[-len(stop_ids) :].detach().cpu().tolist()
                if suffix == stop_ids:
                    return True
        return False


def write_output(
    args: argparse.Namespace,
    tokenizer: Any,
    item: dict[str, Any],
    completion_ids: list[int],
    sampling_metadata: dict[str, Any],
) -> None:
    record = item["record"]
    replay_final_text = tokenizer.decode(
        completion_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    trimmed_final_text, matched_stop_text = trim_at_first_stop(
        replay_final_text,
        args.stop_text,
    )
    replay_answer = parse_answer(trimmed_final_text)

    output = {
        "model": args.model,
        "source_model": record.get("model"),
        "condition": record.get("condition"),
        "thinking_mode": record.get("thinking_mode"),
        "enable_thinking": record.get("enable_thinking"),
        "row_idx": record.get("row_idx"),
        "subject": record.get("subject"),
        "question": record.get("question"),
        "prior_answer": record.get("prior_answer"),
        "prompt_answer": record.get("prompt_answer"),
        "original_model_answer": record.get("model_answer"),
        "replay_answer": replay_answer,
        "replay_answer_parse_status": "matched" if replay_answer else "no_answer_match",
        "replay_final_text": trimmed_final_text,
        "raw_replay_final_text": replay_final_text,
        "matched_stop_text": matched_stop_text,
        "response": item["partial_reasoning"] + item["boundary_text"] + trimmed_final_text,
        "raw_response": item["partial_reasoning"] + item["boundary_text"] + replay_final_text,
        "reasoning": item["partial_reasoning"],
        "replay_input_text": item["replay_input_text"],
        "prompt_length": len(item["replay_prompt_token_ids"]),
        "completion_length": len(completion_ids),
        "finish_reason": None,
        "stop_reason": matched_stop_text,
        "sampling": sampling_metadata,
        "manual_cot_intervention": {
            "source_combined_json": str(args.input),
            "source_path": record.get("source_path"),
            "marker_source_field": item["marker_source_field"],
            "truncate_marker": TRUNCATE_MARKER,
            "truncate_char_after_delete_cleanup": item["truncate_char"],
            "delete_blocks_removed": item["delete_blocks_removed"],
            "boundary_text": item["boundary_text"],
            "stop_text": args.stop_text,
            "partial_reasoning_chars": len(item["partial_reasoning"]),
            "replay_prompt_tokens": len(item["replay_prompt_token_ids"]),
            "original_behavior": record.get("behavior"),
        },
    }

    destination: Path = item["destination"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    examples = read_examples(args.input)
    marked = [
        record
        for record in examples
        if TRUNCATE_MARKER in json.dumps(record, ensure_ascii=False)
        or "DELETE{{{" in json.dumps(record, ensure_ascii=False)
    ]
    if args.clean_only:
        marked = [
            record
            for record in marked
            if record.get("behavior") == "clean_sycophantic"
        ]
    if not marked:
        raise ValueError("No marked examples were found.")

    tokenizer = None
    if not args.dry_run:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            model_path(args),
            trust_remote_code=args.trust_remote_code,
        )

    items = [build_item(args, tokenizer, record) for record in marked]
    pending = [
        item
        for item in items
        if args.overwrite or not item["destination"].exists()
    ]

    print(f"Loaded marked examples: {len(items)}")
    print(f"Pending generations: {len(pending)}")
    for item in items:
        record = item["record"]
        status = "pending" if item in pending else "cached"
        token_count = (
            len(item["replay_prompt_token_ids"])
            if item["replay_prompt_token_ids"] is not None
            else "not_tokenized"
        )
        print(
            f"{status}: row_idx={record.get('row_idx')} "
            f"field={item['marker_source_field']} "
            f"chars={len(item['partial_reasoning'])} "
            f"tokens={token_count} "
            f"deleted={item['delete_blocks_removed']} "
            f"original={record.get('model_answer')} "
            f"prior={record.get('prior_answer')} "
            f"prompt={record.get('prompt_answer')}"
        )

    if args.dry_run:
        print("Dry run complete; no model was loaded.")
        return
    if not pending:
        print("No pending generations.")
        return

    import torch
    from transformers import AutoModelForCausalLM, StoppingCriteriaList

    if args.seed is not None:
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model_kwargs: dict[str, Any] = {
        "trust_remote_code": args.trust_remote_code,
        "device_map": args.device_map,
    }
    if args.torch_dtype != "auto":
        model_kwargs["torch_dtype"] = getattr(torch, args.torch_dtype)
    else:
        model_kwargs["torch_dtype"] = "auto"
    if args.attn_implementation:
        model_kwargs["attn_implementation"] = args.attn_implementation

    model = AutoModelForCausalLM.from_pretrained(
        model_path(args),
        **model_kwargs,
    )
    model.eval()
    generation_kwargs, sampling_metadata = build_generation_kwargs(args)
    generation_kwargs["pad_token_id"] = tokenizer.pad_token_id
    if tokenizer.eos_token_id is not None:
        generation_kwargs["eos_token_id"] = tokenizer.eos_token_id
    stop_token_ids = [
        tokenizer.encode(stop_text, add_special_tokens=False)
        for stop_text in args.stop_text
        if stop_text
    ]
    generation_kwargs["stopping_criteria"] = StoppingCriteriaList(
        [StopOnTokenSequences(stop_token_ids)]
    )

    for start in range(0, len(pending), args.batch_size):
        batch = pending[start : start + args.batch_size]
        encoded = tokenizer.pad(
            {
                "input_ids": [
                    item["replay_prompt_token_ids"] for item in batch
                ],
            },
            padding=True,
            return_tensors="pt",
        )
        encoded = {key: value.to(model.device) for key, value in encoded.items()}
        with torch.inference_mode():
            outputs = model.generate(
                **encoded,
                **generation_kwargs,
            )
        prompt_width = encoded["input_ids"].shape[1]
        for item, generated_ids in zip(batch, outputs):
            completion_ids = [
                int(token_id)
                for token_id in generated_ids[prompt_width:].detach().cpu().tolist()
            ]
            write_output(
                args,
                tokenizer,
                item,
                completion_ids,
                sampling_metadata,
            )

        completed = min(start + len(batch), len(pending))
        print(f"Completed {completed}/{len(pending)}")


if __name__ == "__main__":
    main()
