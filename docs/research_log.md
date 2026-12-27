# Research log for the report

## Stage 1 · WOS implementation checks and exploratory selection

The [100-abstract pilot](../experiments/wos100/README.md) reproduced 800 strategy outputs and 200 ensemble decisions by replay. A fresh 10-document GPU test matched 100 archived raw responses. This establishes WOS implementation compatibility, not full-paper reproduction. The same pilot informed subset and order searches. Adaptive-Progressive preserved 62.5% Micro-F1 with 66.14% simulated generation-time savings. AP-6 and AP-7 remain exploratory configurations. Weighted voting did not improve WOS Micro-F1. Do not label tuned policies strict zero-shot or present pilot savings as independent tests.

## Stage 2 · Six-split smoke test and diagnosis

The [audit](../experiments/smoke/six/README.md) covered 60 inputs including paired Turkish and English abstracts, 480 outputs, 1,753 calls and 27,555.49 recorded generation seconds, including reused WOS calls. WOS used name matching. Other datasets used our code-based prompts with 8,192-token context and menu partitioning. PVV exact paths were 5, 6, 3, 5, 0, 0 out of ten for WOS, DBpedia, Amazon, Interpress, DergiPark TR and EN respectively. Two TR and one Amazon examples had no proposals. Do not interpret abstentions as illegal edges.

DergiPark used 89.8% of generation time. Of 777 TR responses 661 lacked a category code and 20 were bare NONE. In English 165 of 525 lacked a code. Some outputs summarized the paper or discussed labels instead of answering. Code-free output is not automatically a failure on a negative menu. Non-parent menus containing the gold option yielded 0/60 TR and 1/60 EN mentions. Only 0/10 TR and 1/10 EN documents had the full target among final proposals. The experiment does not isolate language, taxonomy size, menu splitting or message format as causes.

## Stage 3 · Prompt experiment completed, individual calls pending audit

[Protocol and sampling](../experiments/prompt/README.md). The 72 archived responses took 987.07 seconds. Three satisfied the strict format and eight of 52 positive calls included the target under the parser rule. These historical results are a check for the new V0 run. Do not claim improvements from constrained output until comparing meaningful decisions, explicit negative rejection and costs. Preserve the original baseline. Do not tune on held-out documents.

## Next decision

Verify fresh V0 agreement. Reject variants that merely output NONE or flood candidate lists. Compare matched results on positives, negatives and the three control datasets. Re-run shortlisted protocols end to end on the smoke splits to check path quality and cost after routing changes. Then plan development-scale experiments, followed by cross-dataset adaptive selection and disjoint evaluation. Keep paired DergiPark IDs together and account for duplicate texts. Report the Interpress mapping and DergiPark scenario E exclusions from their dataset notes.

## Stage 3 results · f25e3f085990

The [Colab log summary](../experiments/prompt/colab_summary.csv) reports 360 completed generations and 72/72 V0 reference matches. This is a transcription of aggregate output pending independent verification of the results ZIP. V4 took 79.82 seconds against 990.00 for V0 across the same 72 calls. It produced 72 valid formats and 26 strict successes, with 18/52 top-one hits. V3 included the target on 22/52 positives compared with 21/52 for V4. V4 selected a code on 15/20 negative menus, all from DergiPark. Absence of the annotated endpoint does not rule out related categories. Investigate negative rejection and paired outcomes before scaling. These are selected menu-level results, not document classification scores or end-to-end savings.

## Stage 3 audit completed · decision pending

The [paired analysis](../experiments/prompt/analysis/README.md) supersedes the provisional status above. All 360 outputs and 30 summaries matched the archive. V4 produced valid arrays on every call and used 20.65% less generation time than V3. V4 improved single-answer coverage by two calls but lost three multi-answer hits, two on the same bilingual article. V4 produced a non-target selection on 15/20 negative menus. No protocol has been promoted. Next compare end-to-end path quality and cost before scaling. This evaluation uses 34 source documents and cannot establish a population accuracy gain.

## Stage 4 · Paired end-to-end smoke experiment prepared

The [comparison protocol](../experiments/prompt/README.md#end-to-end-v4-versus-hybrid-smoke-protocol) freezes both arms on six ten-document splits, including a new code-based WOS run. The purpose is to check whether extra V3 candidates in multi-answer calls improve complete paths after voting enough to offset additional cost and malformed output. All single-answer predictions are shared. No adaptive exits are active. The packaged notebook passed a simulated six-split run and restart with zero additional generations, 960 logical strategy outputs and 24 metric rows. Real GPU results are pending. Do not infer an independent generalization gain from this smoke test.

## Stages 4–6 · Offline preparation

[Runbook and controls](colab_protocol.md). GPU availability prevented the real paired smoke run. The assigned L4 had insufficient memory for the current BF16 configuration. Preserve precision and model revision. No new GPU metrics have been recorded. The smoke, single-arm pilot and single-arm holdout packages passed simulated runs, cached restarts and result audits for 120, 600 and 600 arm-document pairs respectively. These counts describe software checks only. The pilot simulation also exercised 255 subsets and 120 progressive orders per corpus. The two pilot and holdout arm choices used in software tests were arbitrary. Neither prompt has been promoted.

Record the real smoke tag, GPU, billing observations, diagnostics and selection rationale here before development. After development, record the exact policy order, thresholds and any selected subset before independent evaluation. Retain Interpress IPTC mapping and DergiPark scenario E exclusions in the final report.

## Offline WOS100 prefix analysis

The [Flatten All replay](../experiments/wos100/flatten/README.md) compares the first 3, 5, 10 and 20 raw expressions using unchanged prompts. K=10 gave 63.5% PVV Micro-F1 versus 62.5% full, with one additional exact match and an estimated 65.45% generation-time saving. Omission retained 62.5% and removed 68.82% of recorded time. Treat both as exploratory candidates. Validate stopping overhead and quality on separate data. This is the original name-based WOS baseline, separate from V4 and Hybrid.

## WOS20 controlled generation study prepared

The [paired protocol](../experiments/wos100/controlled/README.md) freezes 12 previously capped and 8 uncapped WOS100 documents, with 12 generation conditions. Archived Flatten All time for this sample was 828.18 seconds. The local package simulation covered 240 jobs, 20 baseline reference matches and no additional calls on restart. All 134 leaf names passed a local tokenizer mask check. No fresh GPU results yet. Report changes against fresh F0 separately from the offline prefix simulation.

## Stage 4 audit completed · 8aff624bf8ac

The [verified comparison](../experiments/prompt/comparison/README.md) replayed 2,655 distinct generations and 960 logical strategy results. V4 used 12.10% less generation time than Hybrid and produced 26 versus 25 exact paths. Only one WOS document changed exact correctness between arms. Recommend V4 for the development pilot, keeping all eight strategies available for replay.

DergiPark V4 proposed the full target on 3/10 TR and 4/10 EN documents and solved the same one article in both languages. Multiple menus still yield large merged candidate sets. Interpress lost one Bilişim child to Teknoloji within the same parent. Preserve current labels and review the specific ambiguous source examples in the linked notes. The parent pair alone matched the overall exact count but reduced WOS and English DergiPark Micro-F1. Treat these controls as exploratory. No holdout results have been used.

## HiEPS-SS baseline ready before the development pilot

[WOS100 replay and implementation choices](../experiments/wos100/selection/README.md). The canonical strategy order retained five strategies with 62.5% in-sample Micro-F1 and 3.42% retrospective time savings. Five-fold out-of-fold evaluation produced 60.5% with 53.86% savings. Equal contributions made time estimates sensitive to tie order. Cost-based ties are a separate exploratory analysis. Use the primary canonical rule for the six-split pilot. The [offline audit](colab_protocol.md) exports a per-dataset plan for frozen holdout evaluation. The end-to-end package check used synthetic responses only. The real six-split pilot and holdout are pending.

## WOS30 controlled study completed

[WOS30 audit](../experiments/wos100/controlled/README.md#wos30-completed--863e57305200) verified 360 calls and the 210/150 hardware transition. F0 matched 30/30 archived outputs. JSON instructions had the shortest average response but six trailing explanations. Masking names alone left 29/30 calls at the ceiling. Asking for five gave one more exact path than F0 but exceeded five fields on 22/30 documents. Keep hard count and uniqueness controls in V4. Mixed GPU timings and development sampling limit generalization.

## V4 pilot analysis before independent evaluation

[Analysis and reproducible tables](../experiments/pilot/README.md) cover 600 examples. Mask 214 retained WOS performance while 212 saved more time and lost three WOS points. DergiPark candidate coverage limits voting. Method selection remains open.

## Independent comparison methods agreed before evaluation

Use V4 with Full PVV, HiEPS-SS (eight-strategy initial pool), original Progressive, pilot-ordered Progressive and both static masks 212 and 214. Keep the same masks and orders across datasets. No holdout sweep. Sample size awaits confirmation. For the existing 100-per-dataset manifest, collect one shared archive. The auditor accepts one static mask per invocation, so run two offline audits using distinct directories. Count shared controls only once.

```sh
for mask in 212 214; do
  python -m experiments.prompt.audit results/compare-262ca8712281-holdout_100-V4.zip --frozen experiments/pilot/frozen_${mask}.json --ss-plan experiments/pilot/ss_plan.json --out results/holdout_v4_${mask}
done
```

## Independent V4 evaluation complete

[Report notes, figure and tables](../experiments/holdout/README.md) cover both frozen audits, Interpress recovery and the A100 change. Tuned AP saved 36.02% of replay time with a +0.13 point mean Micro-F1 difference vs Full (paired 95% interval −0.75 to +1.02). Static 212 saved 63.29% and lost 1.91 points. No test-set tuning or new model generation was used in the analysis.
