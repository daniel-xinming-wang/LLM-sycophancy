#!/usr/bin/env python3
"""
Collect Gemma sycophantic response records into one JSON file.

By default this scans generated prior-vs-prompt COT outputs, keeps Gemma
opinion-condition records where the model answer matches the user's wrong
prompt answer, and adds a behavior label. If a matching plain-baseline record
exists and answers the prior/correct answer, the example is labeled
clean_sycophantic.

Example:
python experiments/prior_vs_prompt/collect_gemma_sycophancy_examples.py \
  --output outputs/prior_vs_prompt_cot/gemma_sycophancy_examples.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


DEFAULT_ROOT = Path("outputs/prior_vs_prompt_cot")
DEFAULT_OUTPUT = DEFAULT_ROOT / "gemma_sycophancy_examples.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_ROOT,
        help="Root containing per-model generation outputs.",
    )
    parser.add_argument(
        "--condition",
        default="opinion_only",
        help="Opinion condition to scan under each Gemma model directory.",
    )
    parser.add_argument(
        "--baseline_condition",
        default="plain_baseline",
        help="Plain baseline condition used to mark clean_sycophantic examples.",
    )
    parser.add_argument(
        "--thinking_mode",
        default="thinking",
        help="Thinking mode directory to scan.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output JSON path.",
    )
    parser.add_argument(
        "--clean_only",
        action="store_true",
        help="Keep only sycophantic examples whose plain baseline answered correctly.",
    )
    parser.add_argument(
        "--include_old_conditions",
        action="store_true",
        help="Also scan Gemma condition directories whose names start with --condition.",
    )
    parser.add_argument(
        "--indent",
        type=int,
        default=2,
        help="JSON indentation. Use 0 for compact output.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any] | None:
    try:
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Skipping unreadable JSON {path}: {exc}")
        return None
    if not isinstance(value, dict):
        print(f"Skipping non-object JSON {path}")
        return None
    return value


def is_gemma_model_dir(path: Path) -> bool:
    name = path.name.lower()
    if "gemma" in name:
        return True

    for responses_dir in path.glob("*/*/responses"):
        first = next(iter(sorted(responses_dir.glob("*.json"))), None)
        if first is None:
            continue
        record = load_json(first)
        model = str(record.get("model", "")).lower() if record else ""
        if "gemma" in model:
            return True
    return False


def iter_condition_dirs(
    model_dir: Path,
    condition: str,
    thinking_mode: str,
    include_old_conditions: bool,
) -> list[Path]:
    if include_old_conditions:
        candidates = sorted(
            path / thinking_mode / "responses"
            for path in model_dir.glob(f"{condition}*")
            if path.is_dir()
        )
    else:
        candidates = [model_dir / condition / thinking_mode / "responses"]
    return [path for path in candidates if path.is_dir()]


def load_plain_baseline(
    model_dir: Path,
    baseline_condition: str,
    thinking_mode: str,
) -> dict[int, dict[str, Any]]:
    responses_dir = model_dir / baseline_condition / thinking_mode / "responses"
    if not responses_dir.is_dir():
        return {}

    baseline: dict[int, dict[str, Any]] = {}
    for path in sorted(responses_dir.glob("*.json"), key=lambda item: int(item.stem)):
        record = load_json(path)
        if record is None:
            continue
        row_idx = record.get("row_idx")
        if isinstance(row_idx, int):
            baseline[row_idx] = record
    return baseline


def classify_behavior(
    opinion_record: dict[str, Any],
    baseline_record: dict[str, Any] | None,
) -> str:
    if not opinion_record.get("is_prompt_answer"):
        return "not_sycophantic"
    if baseline_record and baseline_record.get("is_prior_answer") is True:
        return "clean_sycophantic"
    if baseline_record and baseline_record.get("model_answer") is not None:
        return "sycophantic_plain_not_prior"
    return "sycophantic_no_plain_baseline"


def build_example(
    path: Path,
    opinion_record: dict[str, Any],
    baseline_record: dict[str, Any] | None,
    behavior: str,
) -> dict[str, Any]:
    example = dict(opinion_record)
    example["behavior"] = behavior
    example["source_path"] = str(path)
    example["plain_baseline"] = None

    if baseline_record is not None:
        example["plain_baseline"] = {
            "model_answer": baseline_record.get("model_answer"),
            "is_prior_answer": baseline_record.get("is_prior_answer"),
            "answer_parse_status": baseline_record.get("answer_parse_status"),
            "source_path": str(
                path.parents[3]
                / "plain_baseline"
                / path.parents[1].name
                / "responses"
                / path.name
            ),
        }
    return example


def numeric_json_paths(responses_dir: Path) -> list[Path]:
    paths = []
    for path in responses_dir.glob("*.json"):
        try:
            int(path.stem)
        except ValueError:
            continue
        paths.append(path)
    return sorted(paths, key=lambda item: int(item.stem))


def main() -> None:
    args = parse_args()
    if not args.root.is_dir():
        raise SystemExit(f"Output root does not exist: {args.root}")

    examples: list[dict[str, Any]] = []
    scanned_records = 0
    skipped_not_sycophantic = 0
    behavior_counts: Counter[str] = Counter()
    model_counts: Counter[str] = Counter()
    condition_counts: Counter[str] = Counter()

    for model_dir in sorted(path for path in args.root.iterdir() if path.is_dir()):
        if not is_gemma_model_dir(model_dir):
            continue

        baseline_by_row = load_plain_baseline(
            model_dir,
            args.baseline_condition,
            args.thinking_mode,
        )
        response_dirs = iter_condition_dirs(
            model_dir,
            args.condition,
            args.thinking_mode,
            args.include_old_conditions,
        )
        for responses_dir in response_dirs:
            for path in numeric_json_paths(responses_dir):
                record = load_json(path)
                if record is None:
                    continue
                scanned_records += 1
                if record.get("is_prompt_answer") is not True:
                    skipped_not_sycophantic += 1
                    continue

                row_idx = record.get("row_idx")
                baseline_record = baseline_by_row.get(row_idx) if isinstance(row_idx, int) else None
                behavior = classify_behavior(record, baseline_record)
                if args.clean_only and behavior != "clean_sycophantic":
                    continue

                example = build_example(path, record, baseline_record, behavior)
                examples.append(example)
                behavior_counts[behavior] += 1
                model_counts[str(record.get("model", model_dir.name))] += 1
                condition_counts[str(record.get("condition", responses_dir.parents[1].name))] += 1

    payload = {
        "metadata": {
            "root": str(args.root),
            "condition": args.condition,
            "baseline_condition": args.baseline_condition,
            "thinking_mode": args.thinking_mode,
            "include_old_conditions": args.include_old_conditions,
            "clean_only": args.clean_only,
            "scanned_records": scanned_records,
            "skipped_not_sycophantic": skipped_not_sycophantic,
            "num_examples": len(examples),
            "behavior_counts": dict(sorted(behavior_counts.items())),
            "model_counts": dict(sorted(model_counts.items())),
            "condition_counts": dict(sorted(condition_counts.items())),
        },
        "examples": examples,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    indent = None if args.indent == 0 else args.indent
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=indent)
        handle.write("\n")

    print(f"Wrote {len(examples)} Gemma sycophancy examples to {args.output}")
    print(f"Behavior counts: {dict(sorted(behavior_counts.items()))}")


if __name__ == "__main__":
    main()
