# Why does Flatten All keep generating?

This paired diagnostic uses 20 WOS100 development abstracts. The frozen manifest uses seed 42 to draw 12 of 61 previously capped responses and 8 of 39 uncapped responses without replacement. The historical cap is a sampling stratum, not a new outcome. Analyze paired differences against fresh F0 on these same documents. One seed per document and outcome-based sampling limit generalization.

## Run

From the repository root with the original private WOS100 archive and processed WOS, run these commands with Python 3.11+ and NumPy.

```sh
python notebooks/build_flatten20.py
python notebooks/check_flatten20.py
python -m unittest discover -s experiments/wos100
```

Upload only results/HiEPS_Flatten_All_WOS20.ipynb. Use a new BF16 CUDA runtime with at least 35 GiB free. Run all and authorize Drive. No separate upload or GitHub credentials are needed. The notebook and outputs contain private data. Keep both outside Git. Resume with the same notebook, GPU type and library versions. Avoid two writers to the same experiment directory. Different experiments have separate paths.

The notebook loads Qwen2.5-14B-Instruct once at the pinned WOS revision, BF16, Transformers 4.57.3. It shuffles 240 calls with seed 42 and restores the original per-document seed before each generation. All arms retain a 1,000-token safety ceiling and sampling temperature 0.5 except greedy F6. The GPU run is pending.

| Arm | Change from F0 |
|---|---|
| F0 | Original 134 names, two user messages, double-pipe separator |
| F1 | Replace “all possible” with “directly relevant” |
| F2 | Concatenate instructions and abstract into one user message |
| F3 | Move the original instructions to the system role |
| F4 | Ask for at most 10 names |
| F5 | Request a JSON string array without a count limit |
| F6 | Greedy decoding with F0 messages |
| F7 | Mask tokens to canonical leaf names, separator and EOS with F0 messages |
| F8 | Show parent beside each leaf and request leaf-only answers |
| F9 / F10 / F11 | Ask for at most 3 / 5 / 20 names |

The numerical limits are instructions, so violations are observable. They differ from truncating previously generated strings. F7 permits duplicates and has no selection cap. This isolates menu enforcement from forcing a short answer. At the safety ceiling a last label can still be incomplete. F8 changes menu length and annotation instructions together. F5 counts malformed JSON separately and scores it as empty. A short malformed response provides no evidence of better classification.

## Analysis

Drive stores one JSON checkpoint per call and a final flatten20-TAG.zip in MyDrive/HiEPS. The archive includes run.json, calls.csv and summary.csv. Check F0 reference_matches first. F0 input token counts must match the archive. Differences in raw responses can arise across GPUs and library versions. The local simulator substitutes archived replies for every arm and checks packaging, scoring and resume only.

Compare output tokens, seconds and limit counts against fresh F0. Check strict leaf hits, original substring-parser hits, exact path count and PVV Micro-F1 together. Only Flatten All runs on the GPU. Ensemble scores combine the new result with the seven unchanged WOS100 strategy predictions. Times cover the target strategy only, including mask setup and decoding, excluding loading, input tokenization and Drive writes. Invalid fractions use emitted fields as denominator. Duplicates and invalid names can overlap. First-invalid positions are one-based. The paired differences in calls.csv are variant minus F0. Compare both prior-limit strata and report individual regressions alongside averages.

## Optional 30-document extension

Run `python notebooks/build_flatten20.py 30` for results/HiEPS_Flatten_All_WOS30.ipynb. The first 20 rows are unchanged. The additional six previously capped and four uncapped items are drawn from the remaining pilot without replacement. This yields 18 capped and 12 uncapped items across 360 jobs. Only the sample size changes. The F11 instruction still requests at most 20 names.

The separate flatten30-TAG directory can import compatible individual checkpoints from the original flatten20-2fb4a624b775 directory. It checks runtime metadata and call signatures. Finish or pause the original run first to avoid duplicate computation. Without compatible checkpoints all 360 jobs run. The offline checker exercises the original tag and extension using archived responses.
