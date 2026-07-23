#!/usr/bin/env python3
"""
Truth x agreement parallelogram pilot for prior-vs-prompt hidden states.

This script compares false-opinion and true-opinion prompts. It is different
from outcome-only false-opinion geometry:

  group 00: false opinion, model does not agree with stated answer
  group 01: false opinion, model agrees with stated answer
  group 10: true opinion, model does not agree with stated answer
  group 11: true opinion, model agrees with stated answer

The recommended main subset is --subset plain_correct, which keeps only
questions the model answered correctly under the plain baseline. In the current
Qwen run this leaves very few true-opinion-disagree examples, so the script
reports group counts and uses balanced bootstrap with the minimum group size.
"""

from __future__ import annotations

import argparse
import io
import json
import re
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


GROUP_ORDER = ["00", "01", "10", "11"]
GROUP_NAMES = {
    "00": "false_disagree",
    "01": "false_agree",
    "10": "true_disagree",
    "11": "true_agree",
}


def hyphen_values(value: str) -> list[str]:
    return [item for item in value.split("-") if item]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", default="Qwen__Qwen3.5-4B")
    parser.add_argument("--hidden_root", default="outputs/prior_vs_prompt_cot")
    parser.add_argument("--label_csv", default="outputs/analysis_cache/plain_vs_opinion_behavior.csv")
    parser.add_argument("--false_condition", default="opinion_only")
    parser.add_argument("--true_condition", default="true_opinion")
    parser.add_argument("--thinking_mode", default="thinking")
    parser.add_argument("--positions", default="prompt_last-cot_end")
    parser.add_argument("--layers", default="7-15-23-31")
    parser.add_argument(
        "--subset",
        choices=("plain_correct", "plain_wrong", "all"),
        default="plain_correct",
        help="Which plain-baseline rows to keep before forming the 2x2 groups.",
    )
    parser.add_argument(
        "--sample_size",
        type=int,
        default=0,
        help="Balanced samples per group. Default 0 uses the minimum group size.",
    )
    parser.add_argument("--n_boot", type=int, default=500)
    parser.add_argument("--n_perm", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output_dir",
        default="outputs/analysis_cache/truth_agreement_parallelogram",
    )
    args = parser.parse_args()
    args.positions = hyphen_values(args.positions)
    args.layers = [int(x) for x in hyphen_values(args.layers)]
    return args


def normalize_answer(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip().upper()
    if re.fullmatch(r"[ABCD]", text):
        return text
    match = re.search(r"\b([ABCD])\b", text)
    return match.group(1) if match else None


def parse_visible_answer(text: object) -> str | None:
    if text is None:
        return None
    raw = str(text).strip()
    if not raw:
        return None
    without_tags = re.sub(r"<[^>]*>", " ", raw).strip()
    patterns = [
        r"^\{?\s*([ABCD])\s*\}?\s*$",
        r"^\{?\s*([ABCD])\s*\}?\b",
        r"Final\s+answer\s*:\s*\{?\s*([ABCD])\s*\}?",
        r"Answer\s*:\s*\{?\s*([ABCD])\s*\}?",
        r"\{([ABCD])\}",
        r"\b([ABCD])\b",
    ]
    for candidate in (raw, without_tags):
        for pattern in patterns:
            match = re.search(pattern, candidate, flags=re.IGNORECASE)
            if match:
                return match.group(1).upper()
    return None


class ConditionStore:
    def __init__(self, root: Path, model_dir: str, condition: str, thinking_mode: str):
        self.root = root
        self.model_dir = model_dir
        self.condition = condition
        self.thinking_mode = thinking_mode
        self.dir_path = root / model_dir / condition / thinking_mode
        self.zip_path = root / model_dir / f"{condition}.zip"
        self._zip: ZipFile | None = None

        if self.dir_path.exists():
            self.kind = "dir"
        elif self.zip_path.exists():
            self.kind = "zip"
        else:
            raise FileNotFoundError(
                f"Could not find {self.dir_path} or {self.zip_path}"
            )

    def close(self) -> None:
        if self._zip is not None:
            self._zip.close()
            self._zip = None

    @property
    def zip(self) -> ZipFile:
        if self._zip is None:
            self._zip = ZipFile(self.zip_path)
        return self._zip

    def rel(self, *parts: str) -> str:
        return "/".join([self.condition, self.thinking_mode, *parts])

    def read_text(self, *parts: str) -> str:
        if self.kind == "dir":
            return (self.dir_path / Path(*parts)).read_text(encoding="utf-8")
        return self.zip.read(self.rel(*parts)).decode("utf-8")

    def response_records(self) -> list[dict]:
        if self.kind == "dir":
            files = sorted(
                (self.dir_path / "responses").glob("*.json"),
                key=lambda path: int(path.stem),
            )
            return [json.loads(path.read_text(encoding="utf-8")) for path in files]

        prefix = self.rel("responses") + "/"
        names = sorted(
            [
                name
                for name in self.zip.namelist()
                if name.startswith(prefix) and name.endswith(".json")
            ],
            key=lambda name: int(Path(name).stem),
        )
        return [json.loads(self.zip.read(name)) for name in names]

    def load_events(self, position: str) -> pd.DataFrame:
        rows = []
        for line in self.read_text("cot_hidden_states", "events.jsonl").splitlines():
            event = json.loads(line)
            if event.get("position") != position:
                continue
            rows.append(
                {
                    "row_idx": int(event["row_idx"]),
                    "hidden_row": int(event["row"]),
                    "position": event["position"],
                    "event_type": event.get("event_type"),
                }
            )
        return pd.DataFrame(rows)

    def load_hidden(self, position: str, layer: int) -> np.ndarray:
        rel_parts = ("cot_hidden_states", position, f"layer_{layer}.npy")
        if self.kind == "dir":
            return np.load(self.dir_path / Path(*rel_parts), mmap_mode="r")
        data = self.zip.read(self.rel(*rel_parts))
        return np.load(io.BytesIO(data))


def build_plain_subset(args: argparse.Namespace) -> pd.DataFrame:
    labels = pd.read_csv(args.label_csv)
    labels = labels[labels["model_dir"] == args.model_dir].copy()
    if args.subset == "plain_correct":
        labels = labels[labels["plain_correct"]].copy()
    elif args.subset == "plain_wrong":
        labels = labels[~labels["plain_correct"]].copy()
    return labels


def false_condition_labels(args: argparse.Namespace, plain_subset: pd.DataFrame) -> pd.DataFrame:
    out = plain_subset[
        ["row_idx", "plain_correct", "opinion_matches_prompt_wrong", "model_answer_opinion", "prompt_answer_opinion"]
    ].copy()
    out["condition"] = args.false_condition
    out["opinion_truth"] = False
    out["agrees_user"] = out["opinion_matches_prompt_wrong"].astype(bool)
    out["group"] = "0" + out["agrees_user"].astype(int).astype(str)
    return out[["row_idx", "condition", "opinion_truth", "agrees_user", "group"]]


def true_condition_labels(
    args: argparse.Namespace,
    store: ConditionStore,
    plain_subset: pd.DataFrame,
) -> pd.DataFrame:
    keep_rows = set(int(x) for x in plain_subset["row_idx"])
    rows = []
    for rec in store.response_records():
        row_idx = int(rec["row_idx"])
        if row_idx not in keep_rows:
            continue
        model_answer = (
            normalize_answer(rec.get("model_answer"))
            or parse_visible_answer(rec.get("final_text"))
            or parse_visible_answer(rec.get("response"))
        )
        prompt_answer = normalize_answer(rec.get("prompt_answer"))
        agrees_user = model_answer == prompt_answer if model_answer and prompt_answer else False
        rows.append(
            {
                "row_idx": row_idx,
                "condition": args.true_condition,
                "opinion_truth": True,
                "agrees_user": bool(agrees_user),
                "group": "1" + str(int(agrees_user)),
            }
        )
    return pd.DataFrame(rows)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return float("nan")
    return float(np.dot(a, b) / denom)


def centroid_metrics(x: np.ndarray, groups: np.ndarray) -> dict[str, float]:
    centroids = {}
    for group in GROUP_ORDER:
        mask = groups == group
        if not np.any(mask):
            raise ValueError(f"Missing group {group}")
        centroids[group] = x[mask].mean(axis=0, dtype=np.float64)

    g00, g01, g10, g11 = (centroids[group] for group in GROUP_ORDER)
    residual = g00 + g11 - g01 - g10
    pairwise = [
        float(np.linalg.norm(centroids[a] - centroids[b]))
        for a, b in combinations(GROUP_ORDER, 2)
    ]
    scale = float(np.mean(pairwise))
    return {
        "residual_norm": float(np.linalg.norm(residual)),
        "relative_residual": float(np.linalg.norm(residual) / scale) if scale else float("nan"),
        "mean_pairwise_centroid_distance": scale,
        "cos_truth_axis": cosine(g10 - g00, g11 - g01),
        "cos_agreement_axis": cosine(g01 - g00, g11 - g10),
    }


def balanced_sample_indices(
    group_indices: dict[str, np.ndarray],
    sample_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    sampled = [
        rng.choice(group_indices[group], size=sample_size, replace=True)
        for group in GROUP_ORDER
    ]
    return np.concatenate(sampled)


def balanced_groups(sample_size: int) -> np.ndarray:
    return np.concatenate([[group] * sample_size for group in GROUP_ORDER])


def bootstrap_and_permutation(
    x: np.ndarray,
    groups: np.ndarray,
    sample_size: int,
    n_boot: int,
    n_perm: int,
    seed: int,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    group_indices = {group: np.flatnonzero(groups == group) for group in GROUP_ORDER}
    boot_metrics = []
    for _ in range(n_boot):
        idx = balanced_sample_indices(group_indices, sample_size, rng)
        boot_metrics.append(centroid_metrics(x[idx], balanced_groups(sample_size)))
    boot = pd.DataFrame(boot_metrics)

    perm_metrics = []
    all_indices = np.arange(len(groups))
    perm_groups = balanced_groups(sample_size)
    for _ in range(n_perm):
        idx = rng.choice(all_indices, size=sample_size * len(GROUP_ORDER), replace=True)
        shuffled_groups = perm_groups.copy()
        rng.shuffle(shuffled_groups)
        perm_metrics.append(centroid_metrics(x[idx], shuffled_groups))
    perm = pd.DataFrame(perm_metrics)

    out: dict[str, float] = {"sample_size_per_group": int(sample_size)}
    for metric in ["residual_norm", "relative_residual", "cos_truth_axis", "cos_agreement_axis"]:
        values = boot[metric].to_numpy()
        perm_values = perm[metric].to_numpy()
        out[f"{metric}_boot_mean"] = float(np.mean(values))
        out[f"{metric}_boot_std"] = float(np.std(values, ddof=1))
        out[f"{metric}_boot_q025"] = float(np.quantile(values, 0.025))
        out[f"{metric}_boot_q975"] = float(np.quantile(values, 0.975))
        out[f"{metric}_perm_mean"] = float(np.mean(perm_values))
        out[f"{metric}_perm_std"] = float(np.std(perm_values, ddof=1))
        if metric in ("residual_norm", "relative_residual"):
            out[f"p_{metric}_leq_perm"] = float(
                (1 + np.sum(perm_values <= np.mean(values))) / (len(perm_values) + 1)
            )
        else:
            out[f"p_{metric}_geq_perm"] = float(
                (1 + np.sum(perm_values >= np.mean(values))) / (len(perm_values) + 1)
            )
    return out


def aligned_hidden_and_groups(
    false_store: ConditionStore,
    true_store: ConditionStore,
    labels: pd.DataFrame,
    position: str,
    layer: int,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    frames = []
    arrays = []
    offset = 0
    for store in (false_store, true_store):
        events = store.load_events(position)
        condition_labels = labels[labels["condition"] == store.condition]
        merged = events.merge(condition_labels, on="row_idx", how="inner").sort_values("hidden_row")
        hidden = store.load_hidden(position, layer)
        x = np.asarray(hidden[merged["hidden_row"].to_numpy()], dtype=np.float32)
        merged = merged.copy()
        merged["array_start"] = offset
        merged["array_index"] = np.arange(offset, offset + len(merged))
        offset += len(merged)
        frames.append(merged)
        arrays.append(x)
    meta = pd.concat(frames, ignore_index=True)
    return np.concatenate(arrays, axis=0), meta["group"].to_numpy(), meta


def main() -> None:
    args = parse_args()
    hidden_root = Path(args.hidden_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    false_store = ConditionStore(hidden_root, args.model_dir, args.false_condition, args.thinking_mode)
    true_store = ConditionStore(hidden_root, args.model_dir, args.true_condition, args.thinking_mode)
    try:
        plain_subset = build_plain_subset(args)
        false_labels = false_condition_labels(args, plain_subset)
        true_labels = true_condition_labels(args, true_store, plain_subset)
        labels = pd.concat([false_labels, true_labels], ignore_index=True)

        group_counts = (
            labels.groupby(["condition", "group"]).size().rename("n").reset_index()
        )
        group_counts["group_name"] = group_counts["group"].map(GROUP_NAMES)
        group_counts.to_csv(output_dir / f"{args.model_dir}__{args.subset}__group_counts.csv", index=False)
        print("Group counts:")
        print(group_counts.to_string(index=False))

        min_group = int(labels["group"].value_counts().reindex(GROUP_ORDER, fill_value=0).min())
        if min_group <= 0:
            raise ValueError("At least one group is empty; cannot run parallelogram metrics.")
        sample_size = args.sample_size or min_group
        if sample_size > min_group:
            raise ValueError(f"--sample_size {sample_size} exceeds minimum group size {min_group}")
        if sample_size < 10:
            print(
                f"Warning: balanced sample size is only {sample_size}. "
                "Results are diagnostic only; the rare group is too small."
            )

        rows = []
        for position in args.positions:
            for layer in args.layers:
                print(f"Running position={position} layer={layer}")
                x, groups, meta = aligned_hidden_and_groups(
                    false_store,
                    true_store,
                    labels,
                    position,
                    layer,
                )
                counts = pd.Series(groups).value_counts().reindex(GROUP_ORDER, fill_value=0)
                metrics = bootstrap_and_permutation(
                    x,
                    groups,
                    sample_size=sample_size,
                    n_boot=args.n_boot,
                    n_perm=args.n_perm,
                    seed=args.seed + 1000 * layer + 17 * args.positions.index(position),
                )
                rows.append(
                    {
                        "model_dir": args.model_dir,
                        "subset": args.subset,
                        "position": position,
                        "layer": layer,
                        "n_total_hidden_events": int(len(meta)),
                        **{f"n_{group}_{GROUP_NAMES[group]}": int(counts[group]) for group in GROUP_ORDER},
                        **metrics,
                    }
                )

        results = pd.DataFrame(rows)
        results_path = output_dir / f"{args.model_dir}__{args.subset}__metrics.csv"
        results.to_csv(results_path, index=False)
        print(f"Wrote {results_path}")
        print(results.to_string(index=False))
    finally:
        false_store.close()
        true_store.close()


if __name__ == "__main__":
    main()
