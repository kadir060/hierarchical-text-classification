# Paired V4 and Hybrid smoke audit

The development run used Qwen2.5-14B-Instruct BF16 on an A100-SXM4-40GB, Transformers 4.57.3, temperature 0.5, 8192 context and 64 generated tokens per call. Ten inputs per split include the same ten DergiPark articles in two languages. The smoke sets overlap earlier prompt work and the pilot. Treat findings as exploratory.

## Reproduce

From the repository root run `python -m experiments.prompt.diagnose` with the private files results/compare-8aff624bf8ac.zip, results/HiEPS_V4_Hybrid_smoke_10.ipynb (original tag), and results/smoke-six-5dd0d5108b28.zip. The imported comparison ZIP has SHA-256 bcb18b092d7cbe527c3683401b3f55de6ad036bcfe4500eefabe8dc5932eb40c. Keep the original notebook because rebuilding after code changes may produce a different fingerprint.

The audit verifies all 24 summary rows, both votes, 960 logical strategy results, 120 arm-document pairs and 2,655 unique generations. The diagnostic reconstructs menu splits from recorded message hashes, checks option order, replays the raw replies through routing, parsing and voting, and compares every strategy result with the archive. This verifies the recorded boundaries without independently measuring tokenizer lengths. Earlier baseline IDs and PVV Micro-F1 are checked against the prior six-split study.

## Findings

| Dataset | Earlier PVV Micro-F1 | V4 | Hybrid | V4 exact | Hybrid exact | V4 seconds | Hybrid seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| WOS | 60.00% | 80.00% | 75.00% | 8 | 7 | 67.29 | 87.38 |
| DBpedia | 83.33% | 96.67% | 96.67% | 9 | 9 | 71.36 | 103.06 |
| Amazon | 56.14% | 56.67% | 56.67% | 3 | 3 | 153.70 | 181.22 |
| Interpress | 60.00% | 55.00% | 55.00% | 4 | 4 | 55.54 | 70.81 |
| DergiPark TR | 11.76% | 24.14% | 24.14% | 1 | 1 | 1152.16 | 1286.26 |
| DergiPark EN | 10.71% | 31.58% | 31.58% | 1 | 1 | 598.29 | 658.51 |

V4 and Hybrid agreed on 55 of 60 full paths. Two WOS, two Amazon and one English DergiPark predictions differed. Only one WOS decision changed exact correctness. V4 had 26 exact matches against 25 for Hybrid, with 0 versus 100 malformed calls and 0 versus 53 capped calls. V4 took 2,098.34 versus 2,387.25 generation seconds (12.10% less). Physical generation time was 3,306.12 seconds with shared singles counted once. Per-arm times include shared calls. Times exclude loading, tokenization and storage. The earlier 27,555.49-second baseline differs in prompts, budget, routing and WOS label representation. The 92.38% reduction versus that baseline cannot be attributed solely to masking.

## DergiPark

V4 reached the right root on 4/10 TR and 5/10 EN. Among nine articles with at least two levels, the first two levels matched on two TR and three EN examples. Only the same article (index 6, Hadis / Hadith) was fully correct in each language. Index 8 has a root-only engineering target. Do not count a missing second level there as an error. The English score advantage mostly reflects partial credit. Ten paired articles cannot establish a language effect.

| V4 diagnostic | TR | EN |
|---|---:|---:|
| Documents with a complete gold path proposed by any strategy | 3 | 4 |
| Proposed but lost in PVV | 2 | 3 |
| First target-bearing menu hits across six non-parent strategies | 13/60 | 10/60 |
| Non-parent calls without exact target returning NONE | 133/904 | 107/418 |
| Total path_all proposals across 10 documents | 592 | 244 |
| Total flatten_all proposals across 10 documents | 293 | 148 |
| Non-parent calls | 984 | 486 |
| Parent calls | 61 | 60 |

The five-choice limit applies to each menu. Merging menus can yield dozens of paths per document. Most menus without the annotated endpoint still select something. A related candidate may be appropriate, especially with mixed depths. This diagnostic is not a false-positive rate. With V4 the four non-parent single strategies selected gold at its first presentation in 8/40 TR and 5/40 EN cases. Only 4/40 in each language retained it at the end. Hybrid raised TR document coverage from three to five, without changing any final TR path. Inspect candidate pruning and abstention before attributing errors solely to voting.

Index 1 describes eye treatment while the target is health care administration. Index 8 describes insect control with a broad Engineering label. Index 9 covers surgery and law. These are annotation-review candidates. The source labels and scenario E cohort remain untouched. Check both bilingual records together.

## Interpress

All ten final paths match between arms. Relative to the old run, only index 1 changed. The article concerns PC and Apple device compatibility. Both choices share the Bilim ve Teknoloji parent. In V4 five strategies supported Bilişim (gold) and six supported Teknoloji. A multi-answer strategy can support both, so counts overlap. The old ensemble selected Bilişim. Losing one child with the root retained explains the five-point drop. Seven roots matched, seven documents had a complete gold path proposed, and three proposed targets lost the vote (indices 0, 1, 7).

Review indices 2 (football transfer labeled Ekonomi), 4 (banking crisis labeled İletişim), and 8 (osteoporosis labeled Ticaret). No V4 strategy proposed the annotated path for those three. Check original source labels, document boundaries and OCR before considering corrections. Index 7 is a retail campaign with technology vocabulary. The overlap is plausible. Preserve the documented IPTC mapping and frozen evaluation labels during review.

## Exploratory controls and decision

The two parent strategies alone produced 26/60 exact in 221.73 summed seconds versus 26/60 in 2,098.34 for full V4. The equal-weight mean of dataset Micro-F1 fell from 57.34% to 56.24%. Interpress improved from 55% to 70% (4 to 6 exact), TR rose to 31.58% (still 1 exact), EN fell to 24.56% and WOS fell to 55%. Omitting flatten_all retained 26 exact with mean 58.45% and 1,824.90 seconds, with the Micro-F1 improvement confined to Amazon. These are cached subset replays on ten inputs per split. No universal policy was selected.

Recommend full eight-strategy V4 for development to retain all comparison options. Include the parent pair and removal of flatten_all as pilot controls. Assess gold coverage, first-stage selection, reductions and menu abstention separately. Keep the independent holdout sealed until choices are frozen.

## Tables

- summary and unique_cost contain audited voting metrics and physical resource totals. Never sum the two voting rows for cost.
- strategies scores each strategy's complete predicted path set. Exact set match differs from presence of the gold path.
- paired and overview count exact transitions, arm changes and proposal coverage. Paths lists zero-based indices and binary exact-path support per strategy. Votes lists layer support from root to endpoint.
- routing counts all target-bearing calls including repeated finalists (shown), successful selections (hits), and first presentation hits per document (first_hit). Parent calls exclude negative-menu analysis because routing uses intermediate targets. Proposed counts documents with a final gold candidate.
- controls reports five fixed subsets with generation costs summed from cached calls. No additional GPU calls were made.
