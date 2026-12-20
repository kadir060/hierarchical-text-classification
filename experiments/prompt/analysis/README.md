# Matched prompt audit · f25e3f085990

Rebuild from the shared repository root with the original smoke ZIP, local processed splits and replay dependencies.

```bash
python -m experiments.prompt.analyze results/prompts-f25e3f085990.zip
python -m experiments.prompt.paired_analysis
```

Archive SHA-256 is `5033cc6ca9ad2f2f3f46cd50a8ddf43fe4851dca4026f1d5d7dde65334e6794d`. The importer also accepts the original Drive download path. It verifies the archive, regenerates the frozen manifest, checks prompt hashes and seeds, regrades 360 raw responses, reconciles every logged row and 30 summary rows and verifies all 72 V0 fingerprints. V3 and V4 had identical chat input hashes and token counts in every pair. The GPU was an A100-SXM4-80GB. Recorded generation times exclude loading and prompt tokenization. Only V4 includes mask setup.

[Groups](groups.csv) contains sums by protocol and dimension. [Decisions](decisions.csv) includes every scored call. [Pairs](paired.csv) aligns V3 and V4 by menu. [Documents](documents.csv) aggregates repeated calls by source split index, without inferring document-level classifications. [Intervals](intervals.csv) reports V4 minus V3 in fractions. Use the frozen [definitions](../README.md). A positive menu contains the annotated target. An absent target is a proxy for requiring NONE. Parent calls test only the first root decision. Loose hits can include codes inside malformed prose. Strict success requires a valid format plus a hit or an appropriate explicit NONE.

## Results by protocol

| Protocol | Format /72 | Hit /52 | First /52 | Correct NONE /20 | Strict success /72 | Seconds | Generated tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| V0 | 3 | 8 | 7 | 0 | 0 | 990.00 | 18135 |
| V1 | 23 | 17 | 12 | 7 | 13 | 194.81 | 2814 |
| V2 | 27 | 19 | 13 | 7 | 13 | 134.24 | 1804 |
| V3 | 54 | 22 | 16 | 2 | 20 | 100.59 | 1158 |
| V4 | 72 | 21 | 18 | 5 | 26 | 79.82 | 738 |

V4 reduced measured seconds by 20.65% relative to V3 and 91.94% relative to V0. Only V3 versus V4 isolates masking. Costs apply to these fixed menus. Earlier decisions will change which later calls happen in production.

## Stratified results

| Source | Positive menus | V3 hits | V4 hits | V3 first | V4 first | V3 / V4 seconds |
|---|---:|---:|---:|---:|---:|---:|
| DergiPark TR | 14 | 6 | 6 | 2 | 3 | 41.14 / 31.07 |
| DergiPark EN | 14 | 5 | 3 | 3 | 3 | 36.10 / 30.95 |
| Amazon | 8 | 1 | 2 | 1 | 2 | 9.82 / 8.82 |
| DBpedia | 8 | 5 | 5 | 5 | 5 | 8.16 / 4.77 |
| Interpress | 8 | 5 | 5 | 5 | 5 | 5.37 / 4.20 |

Across all Turkish positives V3 and V4 both hit 11/22. Across English positives they hit 11/30 and 10/30. These pools differ in domain. Within matched DergiPark views V4 selected the right target first equally often (3/14 each). It rejected 4/10 Turkish and 1/10 English negatives. Chunk boundaries differ between languages. No language effect can be isolated.

| Strategy | Positive menus | V3 hits | V4 hits |
|---|---:|---:|---:|
| path_single | 7 | 2 | 2 |
| path_all | 7 | 2 | 2 |
| bfs_single | 7 | 0 | 3 |
| dfs_single | 7 | 2 | 1 |
| flatten_single | 5 | 1 | 1 |
| flatten_all | 5 | 4 | 2 |
| parent_single | 7 | 4 | 4 |
| parent_all | 7 | 7 | 6 |

Single-answer hits rose from 9 to 11 of 33. Multi-answer hits fell from 13 to 10 of 19, while first hits stayed at 7. Across all 25 multi-answer menus V3 selected 92 codes and V4 selected 70. The three extra multi-answer V3 hits were ranks 3, 5 and 5. Both rank-5 hits came from the same bilingual article (index 5). V3 generated malformed BFS responses with ancestors instead of codes. V4 gained three positive BFS decisions and three correct BFS rejections. One lost DFS hit was an extracted code from malformed JSON content.

For 1–50, 51–200 and 201+ options V3 hits were 14/20, 2/5 and 6/27. V4 hits were 13/20, 3/5 and 5/27. These exploratory bins confound strategy, domain, level and language. For example, parent calls test roots. Do not infer a causal size threshold.

## Error accounting and uncertainty

V3 and V4 both incorrectly returned explicit NONE on amazon-5-flatten_all-0 and dergipark_en-1-path_all-5. On 20 negatives V3 returned two strict NONE answers, 14 non-target selections and four unparseable or otherwise empty responses. V4 returned five strict NONE answers and 15 non-target selections. Thus V4 improved explicit rejection but did not reduce wrong selections. V1 and V2 rejected seven, but had ten and nine non-target selections respectively. No negative menus outside DergiPark were sampled.

Among 52 positive pairs both hit 18, V3 alone hit four, V4 alone hit three and neither hit 27. Across 44 document views, V4 gained first hits in three and lost one in one. The exploratory paired percentile bootstrap used 10,000 resamples (seed 42) over 34 source documents within four source strata, retaining all calls and both DergiPark languages together. V4 minus V3 first-hit difference was +3.85 points (95% interval −3.70 to +11.11). Hit difference was −1.92 (−14.00 to +8.33). Strict success difference was +8.33 (−2.86 to +20.27). Sampling was purposive. Intervals describe instability within the pilot only.

## Decision pending

Shortlist V4 for a uniform protocol. Compare with V4 on single and V3 on multi as a separate exploratory arm. The latter changes nominal coverage to 24/52 on the same selection data, so it needs independent evaluation and a defined parser for malformed V3 responses. Test complete paths on the same smoke documents first, preserving WOS as a reference. Track full-path accuracy, abstentions, valid paths, total cost and spurious candidates on negative chunks. Use disjoint development documents before freezing a policy. Do not replace the baseline yet.
