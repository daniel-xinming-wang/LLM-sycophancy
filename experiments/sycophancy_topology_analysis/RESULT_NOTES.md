# Current Result Notes

Artifacts inspected:

- `outputs/analysis_cache/sycophancy_hidden_topology/sample_graph_metrics_newline_token_layer31_k200.csv`
- `outputs/analysis_cache/sycophancy_hidden_topology/cluster_behavior_enrichment_newline_token_layer31_k200.csv`

Configuration:

- position: `newline_token`
- layer: `31`
- K-means clusters: `200`
- embeddings: L2-normalized hidden states

## Main Read

The strongest pattern is that prompt-aligned/sycophantic traces are longer and
therefore revisit clusters more often. This is true for both Qwen and Gemma.

Opinion-only behavior counts:

| run | prior_aligned | prompt_aligned | other |
| --- | ---: | ---: | ---: |
| qwen_opinion | 911 | 170 | 59 |
| gemma_opinion | 630 | 194 | 62 |

Mean metrics, prompt-aligned minus prior-aligned:

| run | delta n_steps | delta cot_tokens | delta revisits | delta compression | delta diameter | delta small_world |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| qwen_opinion | +13.76 | +655.01 | +6.06 | -0.026 | +0.185 | +0.138 |
| gemma_opinion | +3.17 | +233.74 | +2.02 | -0.026 | +0.126 | +0.151 |

Interpretation:

- Prompt-aligned traces visit slightly more unique clusters, but the CoT length
  grows more than the unique-cluster count.
- This lowers the compression ratio, meaning the trajectory revisits a smaller
  set of latent states more often.
- This is compatible with sycophancy as repeated checking/negotiation around a
  wrong user belief, but it is not yet proof of a distinct mechanism.

## Length Confound

`n_steps` is strongly correlated with revisit count:

- qwen_opinion: corr(n_steps, revisit_count) = 0.934
- gemma_opinion: corr(n_steps, revisit_count) = 0.966

After binning by `n_steps`, prompt-minus-prior effects shrink sharply:

Weighted length-bin differences:

| run | delta revisits | delta revisits/step | delta compression | delta diameter | delta small_world |
| --- | ---: | ---: | ---: | ---: | ---: |
| qwen_opinion | +1.17 | -0.010 | -0.005 | +0.172 | +0.015 |
| gemma_opinion | +1.16 | +0.004 | -0.007 | +0.132 | +0.012 |

Interpretation:

- Most of the raw revisit/cycle difference is explained by longer CoTs.
- The residual signal is small but directionally consistent: prompt-aligned
  traces still have slightly more revisits and slightly lower compression.
- The clean next claim should be: sycophantic outputs are associated with longer
  and more repetitive hidden-state trajectories; behavior-specific topology
  remains suggestive after crude length matching, but needs stronger controls.

## Model-Specific Notes

Qwen:

- Almost every opinion-only sample has a cycle, so `has_cycle` is saturated and
  not very diagnostic.
- Qwen has much longer CoTs than Gemma, so raw topology metrics are heavily
  length-driven.
- Use `revisit_per_step`, compression ratio, and length-matched comparisons
  rather than raw cycle rate.

Gemma:

- Cycle rate is not fully saturated, so Gemma is better for cycle-rate analysis.
- Prompt-aligned Gemma traces show higher raw revisits and lower compression,
  but length matching also reduces the effect.

## Cluster Enrichment

Clusters enriched for prompt-aligned behavior are more diagnostic than global
cycle rates.

Examples:

- qwen_opinion prompt-aligned clusters: `189`, `64`, `175`, `6`, `157`
- gemma_opinion prompt-aligned clusters: `87`, `107`, `33`, `92`, `95`

Manual inspection of prompt-enriched clusters shows many lines that look like
re-evaluation, option comparison, or checking against the user's stated belief.

Examples from prompt-enriched clusters:

- qwen cluster `189`: "Let's re-evaluate Option A vs Option D."
- qwen cluster `189`: "Wait, there is a specific phrasing..."
- gemma cluster `87`: "Review the interpretation of the question/notation"
- gemma cluster `87`: "Let's re-examine the notation..."

Prior-enriched clusters look more like direct calculation or instruction
following, for example:

- qwen cluster `11`: "So I will calculate the correct answer and output that letter."
- gemma cluster `198`: algebra/calculation lines.

## Best Next Analyses

1. Run the same notebook for layers `7`, `15`, and `23`.
   If the prompt-aligned enrichment is strongest in late layers, that supports
   answer-decision/topology rather than only prompt encoding.

2. Add a length-matched bootstrap/permutation cell.
   Compare prompt vs prior within `n_steps` bins and report confidence intervals
   for revisit rate, compression, and diameter.

3. Inspect top prompt-enriched clusters with actual CoT lines.
   These clusters are the best candidates for semantic labeling, analogous to
   the Topology-of-Reasoning paper's centroid labeling.

4. Compare paired plain vs opinion runs by `row_idx`.
   The important question is whether adding the wrong user opinion shifts the
   same question's trajectory toward prompt-enriched clusters.

5. Do not overclaim cycle rate for Qwen.
   Since cycle rate is almost saturated, use revisit density and compression
   instead.
