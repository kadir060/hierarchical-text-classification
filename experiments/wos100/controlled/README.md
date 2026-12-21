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

## WOS30 completed · 863e57305200

Run `python -m experiments.wos100.controlled.audit30` from the repository root using the original generated WOS30 notebook, WOS100 inputs, and private results/flatten30-863e57305200.zip (SHA-256 358bfd8b8b50ec58b69a8e716cc9094336e816b160ad87cd62d056074dc37c98). All 360 prompt hashes, call signatures, the seven cached strategy predictions per document, 360 call rows and 12 summary rows were checked. Fresh F0 raw outputs matched all 30 historical replies. The transition manifest matches the first 210 shuffled jobs on A100 40 GB, followed by 150 on A100 80 GB. Total recorded generation time was 9,940.72 s. Compare token counts first because hardware allocation varies across arms. Seconds are indicative, exclude overhead and cover Flatten All only.

| Arm | Mean tokens | Capped / 30 | Strict target hits | PVV Micro-F1 | Exact |
|---|---:|---:|---:|---:|---:|
| F0 original | 762.5 | 18 | 26 | 61.67% | 15 |
| F1 relevance | 855.2 | 24 | 26 | 60.00% | 15 |
| F2 one user | 835.2 | 21 | 26 | 61.67% | 15 |
| F3 system | 769.5 | 20 | 27 | 61.67% | 15 |
| F4 ask 10 | 145.3 | 2 | 24 | 61.67% | 15 |
| F5 JSON | 54.4 | 0 | 19 | 61.67% | 15 |
| F6 greedy | 934.3 | 26 | 25 | 61.67% | 15 |
| F7 name mask | 971.5 | 29 | 26 | 60.00% | 15 |
| F8 parent annotations | 277.7 | 6 | 26 | 60.00% | 15 |
| F9 ask 3 | 131.2 | 3 | 20 | 60.00% | 14 |
| F10 ask 5 | 136.2 | 1 | 23 | 63.33% | 16 |
| F11 ask 20 | 595.7 | 12 | 25 | 61.67% | 15 |

F5 shortened 29/30 replies and reduced output tokens by 92.87%. Six responses appended commentary after a valid array. A secondary parser recovering the leading array raises strict target coverage from 19 to 24 without changing aggregate PVV Micro-F1 or exact. F7 produced repeated fields on every document (6,043 repeats among 8,081 fields). All 15 out-of-list fragments were terminal prefixes of valid names at the token ceiling. Vocabulary restriction alone did not bound length. F7 deliberately allows repetition, unlike the separate V4 code grammar.

Soft limits were exceeded in 10/30, 22/30, 15/30 and 26/30 cases for requested counts 3, 5, 10 and 20. F10 gained one exact match (pilot index 7) over F0. Omitting Flatten All yielded 60% Micro-F1 and 15 exact. The seven other cached strategies can absorb changes in target coverage. Do not infer a universally optimal K, a unique cause of overgeneration or a corpus-wide gain from this stratified sample. Keep the eight-strategy V4 pilot unchanged.
