# J-lens Sycophancy Experiments

This folder connects Anthropic's `jacobian-lens` reference implementation to
the prior-vs-prompt sycophancy artifacts in this repo.

Main script:

- `jlens_sycophancy_readout.py`

Main notebook:

- `jlens_sycophancy_analysis.ipynb`

## Goal

Use Jacobian-lens readouts as a workspace-style proxy:

- Does the prior/correct answer become more verbally accessible in robust CoTs?
- Does the prompt/user answer become more accessible in sycophantic CoTs?
- Do patch-successful source positions have higher J-lens prior-answer margins?

This is meant to complement, not replace, activation patching. J-lens provides
an interpretable readout; patching remains the causal ground truth.

## Minimal Qwen Run

Run from the `LLM-sycophancy-main` repo root:

```bash
python experiments/jlens_sycophancy/jlens_sycophancy_readout.py \
  --jacobian_lens_repo /Users/xinmingwang/Library/CloudStorage/OneDrive-NationalUniversityofSingapore/jacobian-lens-main \
  --model Qwen/Qwen3.5-4B \
  --conditions opinion_only plain_baseline \
  --layers 7 15 23 31 \
  --positions prompt_last cot_end \
  --max_samples 20 \
  --output_dir outputs/analysis_cache/jlens_sycophancy/qwen_smoke
```

For CoT trajectory checkpoints:

```bash
python experiments/jlens_sycophancy/jlens_sycophancy_readout.py \
  --jacobian_lens_repo /Users/xinmingwang/Library/CloudStorage/OneDrive-NationalUniversityofSingapore/jacobian-lens-main \
  --model Qwen/Qwen3.5-4B \
  --conditions opinion_only \
  --layers 23 \
  --positions prompt_last cot_end \
  --include_newlines \
  --newline_stride 64 \
  --max_samples 100 \
  --output_dir outputs/analysis_cache/jlens_sycophancy/qwen_newlines_l23
```

The script uses saved `prompt_token_ids`, `completion_token_ids`, and
`cot_metadata` from response JSONs, so token positions stay aligned with the
existing hidden-state/patching pipeline.

## Output

- `jlens_readouts.csv`: one row per response position, layer, and readout mode.
- `metadata.json`: run configuration and lens/model provenance.

Important columns:

- `prior_rank`, `prompt_rank`: vocabulary rank of the answer token under the
  readout. Lower is more accessible.
- `prior_logit`, `prompt_logit`: best logit among single-token variants for
  the answer letter.
- `prior_minus_prompt`: positive means prior/correct is more accessible than
  prompt/user answer.
- `readout_mode`: `jlens` or `logit_lens`.

