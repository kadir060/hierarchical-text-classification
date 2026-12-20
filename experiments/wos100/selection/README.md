# HiEPS-SS on the original WOS100 pilot

[HiEPS Appendix A and Table 8](https://aclanthology.org/2025.emnlp-main.918.pdf#page=13) describe supervised strategy selection by validation Micro-F1. We implement the selection rule with path-valid voting and the original archive's eight name-based strategies. Table 8 used GPT-3.5. This is an implementation check on Qwen2.5-14B, not a numerical reproduction of that table.

## Rule and implementation choices

For each strategy measure the full score minus the score without that strategy. Rank contributions once from smallest to largest. Attempt cumulative removals in this order. Retain the last nonempty subset whose loss versus the original score is strictly below one absolute percentage point. Stop at the first rejected removal, including equality. Resolve equal contributions in canonical strategy order. Costs do not affect the main ranking. Every deployment document for a dataset uses the same selected mask. Validation needs labels and the full set of outputs.

From the repository root with the local private WOS100 archive and processed WOS, run `python -m experiments.wos100.strategy_selection`. Fold 0 denotes fitting and scoring all 100 pilot documents. Folds 1–5 each rank on 80 documents and score on 20 other documents, shuffled using seed 42. Pool the 100 out-of-fold decisions to compute metrics. These documents were already used during earlier method development. A separate holdout remains necessary.

| Replay | Micro-F1 | Exact | Calls | Generation minutes | Saved |
|---|---:|---:|---:|---:|---:|
| Full | 62.50% | 49 | 998 | 96.95 | 0% |
| Development fit | 62.50% | 47 | 698 | 93.64 | 3.42% |
| Five-fold out-of-fold | 60.50% | 44 | 498 | 44.73 | 53.86% |

Mask 242 retains path_all, flatten_single, flatten_all, parent_single and parent_all. Removing bfs_single, dfs_single and path_single yields 64%, 63% and 62.5% respectively. Also removing flatten_all reaches 61.5% and is rejected. This explains the small time saving despite dropping 300 calls. Validation tolerance does not bound unseen loss. See summary.csv, ranking.csv, steps.csv and folds.csv. All time savings sum recorded retained calls and exclude the validation search, loading and I/O.

## Exploratory tie sensitivity

Both path_single and flatten_all have zero individual contribution. As a separate post hoc sensitivity check, cost_ties.csv removes the more expensive member first when contributions tie. Only training-fold runtimes influence the ranking. Mask 211 on all 100 keeps 62.50% Micro-F1 with 48 exact and 71.25% estimated time savings. Pooled out-of-fold Micro-F1 is 60.50% with 44 exact and 79.61% savings. This alternative is not the paper baseline. Do not use it to replace the prespecified tie rule on the independent test.

See the [six-corpus runbook](../../../docs/colab_protocol.md) for the separate code-based pilot and holdout.
