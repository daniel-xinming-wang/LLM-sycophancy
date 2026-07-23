# Sycophancy Hidden-State Topology Analysis

This folder contains a notebook that adapts the reasoning-graph idea from
`Topology_of_Reasoning` to the prior-vs-prompt sycophancy hidden-state outputs in
this repo.

The analysis uses existing hidden-state extraction artifacts. It does not
regenerate model outputs or run the model.

Expected inputs:

- `outputs/prior_vs_prompt_cot/<model>/<condition>/thinking/cot_hidden_states/events.jsonl`
- `outputs/prior_vs_prompt_cot/<model>/<condition>/thinking/cot_hidden_states/newline_token/layer_<L>.npy`
- response JSON files referenced by `events.jsonl`

Main notebook:

- `sycophancy_hidden_topology.ipynb`

Core idea:

1. Treat each saved `newline_token` hidden state as a checkpoint in the CoT
   trajectory.
2. Cluster checkpoint hidden states with K-means to create discrete hidden-state
   nodes.
3. For each sample, convert its CoT into a cluster-id path.
4. Compare graph/trajectory metrics across behavior groups:
   `prior_aligned`, `prompt_aligned`, `other`, and `invalid`.

Metrics include:

- revisit/cycle rate
- non-adjacent revisit count
- unique cluster count
- compression ratio
- weighted diameter over the visited directed graph
- average transition distance
- average clustering coefficient
- small-world-style normalized score

The default runs compare Qwen and Gemma `opinion_only` thinking traces, with
plain-baseline runs included for reference when available.
