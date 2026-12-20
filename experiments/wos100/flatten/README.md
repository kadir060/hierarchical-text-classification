# How much of Flatten All does WOS voting need?

On the original 100 Qwen2.5-14B WOS pilot abstracts, retain the first K nonempty, delimiter-separated expressions in generation order. Invalid names and duplicates consume slots. Reuse the original substring matcher, deduplication, inferred parents and tie order. Keep the other seven strategies unchanged. The full replay checks every Flatten All label vector and all 200 ensemble decisions against the export. Omission matches the independent mask 223 sweep.

![Timing diagnostics and paired replay](cost.png)

| Retained | Strict / parsed target hits | PVV Micro-F1 | Exact PVV | MV Micro-F1 | Total minutes | Saved |
|---|---:|---:|---:|---:|---:|---:|
| Full | 91 / 93 | 62.5% | 49 | 60.0% | 96.95 | 0% |
| 3 | 63 / 64 | 62.5% | 48 | 59.5% | 31.31 | 67.71% |
| 5 | 72 / 74 | 63.0% | 49 | 60.0% | 31.94 | 67.06% |
| 10 | 77 / 79 | 63.5% | 50 | 60.5% | 33.50 | 65.45% |
| 20 | 86 / 88 | 63.0% | 50 | 60.5% | 36.39 | 62.47% |
| Omit | — | 62.5% | 49 | 59.5% | 30.23 | 68.82% |

Strict hits use exact lowercased, trimmed leaf names. Parsed hits include the original matcher's substring matches. Both count documents covered by Flatten All alone. All PVV variants produced 100 valid paths. At K=10 only indices 45 and 55 changed. One gained the correct parent and the other gained the full path. Only one additional exact match supports the apparent gain. Omission changes two paths while retaining aggregate Micro-F1 and exact count. Compare both candidates on unseen documents before selection claims. No adaptive savings are added here.

## Diagnostics and timing assumptions

Of 17,374 raw expressions, 11,172 failed exact leaf matching and 5,186 repeated an earlier normalized expression in the same document. These sets overlap. The median first mismatch among affected documents was position four. Of 100 calls, 61 hit the 1,000-token ceiling and consumed 3,238.69 seconds. Output length tracked seconds closely (Pearson r = 0.9998). The logs cannot identify a causal prompt feature.

Only total call durations were archived. Full and omission sum observed generation times. For truncated calls estimate seconds by least squares on the 200 recorded Flatten Single and Flatten All calls with the same label list. The model includes an intercept, input tokens and output tokens in that order. See timing.json for coefficients and in-sample diagnostics. Token counts include the separator needed to detect a complete Kth expression. Decoded strings can retokenize differently and EOS is absent. Unchanged calls keep their recorded counts and times. The seven other strategies cost 1,813.66 seconds throughout. No Drive, loading, tokenization, stopping logic or billing overhead is modeled. Postprocessing alone saves no GPU time. Actual savings require stopping during generation. A new prompt requesting K answers may change the prefix itself.

## Reproduce from the repository root

Use the original private archive and processed WOS data described in the parent README. Supply the Qwen2.5-14B-Instruct tokenizer.json (revision cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8, file digest in timing.json). Install numpy and tokenizers for replay, matplotlib for the optional chart.

```sh
python -m experiments.wos100.flatten_prefix /path/to/tokenizer.json
python experiments/wos100/flatten/plot.py
python -m unittest discover -s experiments/wos100
```

The summary contains two vote rows per cap with identical resource totals. Count each cap once. Decisions and diagnostics use zero-based pilot indices. The original abstracts and raw completions stay private.
