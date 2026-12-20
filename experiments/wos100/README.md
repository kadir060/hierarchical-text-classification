# WOS Qwen2.5-14B subset replay

From the repository root, prepare WOS as in the main README. Place the original Colab export in the ignored results directory. The replay uses only Python 3.11+ standard libraries. The optional figure uses pandas, numpy and matplotlib.

```bash
python experiments/wos100/sweep.py results/wos100_qwen14b_results.zip
python experiments/wos100/plot.py results/wos100_sweep
```

Source archive SHA256 7a3a94788f3144b89c14947b7c1d34aa8e317691143f8d7ee4a79f0c3536ccd7. The ZIP is not distributed in Git. The checked-in summary CSVs contain no article texts. Each mask uses the bit order in sweep.KEYS (least significant first). Input labels are the parsed predictions.csv values. The original parser independently reproduced all 800 strategy rows from the stored outputs. The replay checks document order, text, labels, call metadata and all 100 baseline decisions for both voting rules. The decision log uses original label IDs and -1 for missing predictions.

## Report notes

We replayed all 255 nonempty subsets of eight HiEPS strategies on the same 100 WOS abstracts using cached Qwen2.5-14B-Instruct BF16 generations (A100, temperature 0.5, maximum 1,000 new tokens). Candidate labels were pooled in notebook order. Majority voting chooses the first mode on ties. Path-valid voting maximizes the product of parent frequency and squared child frequency among legal pairs. Missing votes are dropped unless a level has no candidates. As in the reference, no valid pair yields abstention and a missing child can produce a parent-only prediction. For 14 of 25,500 subset-document cases with no parent, the reference would index a missing parent. We explicitly abstain in these cases. All remaining 25,486 PVV decisions and all majority decisions matched a separate call to the original voting functions. Single-strategy PVV can differ from direct prediction. Direct single-answer scores are in single_direct.csv.

Costs sum recorded generation times across the included strategies, excluding I/O and orchestration. No fresh models were run. Time is not a billed price. PVV mask 255 produced 62.5% micro-F1 and 49% exact match in 5817.26 generation seconds. Mask 145 reached 63.0% and 49% in 544.02 seconds. Its paired difference has an exploratory 95% bootstrap interval of -4.5 to +6.0 percentage points (10,000 paired document resamples, seed 42). Mask 186 reached 65.0% in 5528.12 seconds. Mask 224 maximized exact match at 52%. Selection and evaluation used the same pilot, so these differences are exploratory and subject to selection bias. Validate fixed masks on disjoint documents before claiming improvement. This static subset study is not document-adaptive strategy selection.

## Independent holdout protocol

Run `python experiments/wos100/holdout.py` from the repository root with the original sibling HiEPS/WOS100_Colab.ipynb template and processed WOS. Keep results/WOS_holdout_100.ipynb private because it includes text. Use A100 BF16 and Run all. The notebook pins the pilot model revision, resumes in a separate Drive directory, and writes comparison.csv and a ZIP. Each strategy runs once per document. Cost is summed generation time, excluding loading and I/O.

Seed 43 selects 100 test documents after excluding pilot texts and deduplicating by casefold and whitespace. The frozen IDs are in holdout_ids.json. Compare masks 255, 145, 17 and 186 by path-valid voting. Report micro-F1, exact match, validity and generation seconds. Keep the pilot separate. No holdout scores are reported until inference completes.

## Adaptive and weighted hypotheses on the original pilot

![Pilot results](hypotheses.png)

From the repository root use the ZIP above and run the following commands. The replay uses only the Python standard library. Plotting requires matplotlib.

```bash
python experiments/wos100/hypotheses.py
python -m unittest discover -s experiments/wos100
tr -d '\r' < results/wos100_hypotheses/summary.csv > experiments/wos100/hypotheses.csv
tr -d '\r' < results/wos100_hypotheses/weights.csv > experiments/wos100/weights.csv
python experiments/wos100/plot_hypotheses.py
```

[Scores and resources](hypotheses.csv) are pooled across 100 articles. [Weights](weights.csv) use five shuffled folds, seed 42, 80 training and 20 held-out records per fold. All 100 texts are unique after case and whitespace normalization. Per-document routes, predictions, folds, lengths and costs stay in results/wos100_hypotheses/decisions.csv. No new model generations are involved.

1. A2 and A3 require unanimous valid path agreement from the first two or three single-answer strategies in path, DFS, flatten, BFS, parent order. Progressive checks a strict majority of all strategies attempted after each of 2 through 5. Invalid outputs cannot vote and still count in the denominator. On failure use all eight strategies in the original voting order, reusing the earlier calls.
2. Global uses each strategy's pooled Micro-F1 across both levels as its weight. Level estimates Micro-F1 independently per level. Training uses unique valid candidates per level, counting missed targets and extra predictions. The same weight applies to every vote from that strategy at that level. Apply the original parent probability times squared child probability. Zero weights contribute nothing. Equal weights are checked against every original subset decision.
3. Combined policies use the same early exits and apply Level weights only on fallback. Static-CV independently selects the cheapest subset on each training fold within 0.01 Micro-F1 of its full baseline. Selected masks in fold order were 17, 85, 145, 17, 24. These fitted comparisons use validation labels. They are not strict zero-shot estimates.

Progressive stopped after 2, 3, 5 or 8 strategies on 49, 18, 6 and 27 documents respectively. It changed five paths relative to Original. Two gained a correct label, two lost one and one retained the same number. A2 and A3 reproduced every baseline path. Level changed three decisions and lost three correct labels overall. Static-CV missed the tolerance despite satisfying it on training folds.

The exploratory target was at most one percentage point of Micro-F1 loss. The paired percentile intervals (delta_low and delta_high in fractional units) use 10,000 document resamples with seed 42, conditional on already fitted predictions. They omit training and model-selection uncertainty. Identical predictions give zero bootstrap spread on this sample. Progressive spans minus two to plus two percentage points. These results do not establish noninferiority on unseen documents. The independent notebook above evaluates fixed masks only. The present study uses the pilot only.

## Progressive order experiment

Run `python experiments/wos100/order_search.py` from the project root with the pilot ZIP above. The script regenerates [120 permutations](orders/all.csv), [comparison](orders/summary.csv), [fold scores](orders/folds.csv), [subgroups](orders/groups.csv) and [fallback ablations](orders/fallback.csv). Order names omit the single suffix. Fallback voting always uses canonical KEYS order so tie breaking stays fixed. Costs include every call of each selected strategy once. They assume independent, cached generations and exclude scheduling overhead.

The first two strategies can swap without affecting agreement or cost. A strict majority at step four would already have had two votes at step three, so step four never stops. The final two singles can therefore also swap. This leaves 30 cost profiles. The fastest four equivalent orders start with flatten and path in either order, followed by parent, then BFS and DFS in either order.

Each five-fold training search minimizes generation seconds subject to no loss of exact match or validity and either zero or one percentage point of Micro-F1 tolerance against Original. Ties prefer higher Micro-F1 then alphabetical order. Fall back to Original if infeasible. Both policies chose the same representative in every fold. All net Micro-F1 improvement came from one test fold. Bootstrap intervals compare fixed predictions to Original and omit selection uncertainty. These results use the same pilot as method design.

Length groups are equal-sized ranks by whitespace word count with ties in pilot order. Gold categories are diagnostic only. The fastest order stopped early on 79 records with 43 exact paths. The 21 remaining articles consumed 93.7% of generation time. The secondary exploratory ablation freezes the fastest order, changes only the fallback subset and does not refit in each fold. Omitting flatten_all retained Micro-F1 and exact match with slightly lower Macro-F1. Validate both versions on independent data before adoption.

## Flatten All prefix replay

See the [paired WOS100 replay](flatten/README.md) for the four prefix limits, omission control, diagnostics and timing estimates.

## Controlled generation study

[WOS20 paired prompt and decoding study](controlled/README.md) tests twelve conditions with a fresh original-prompt control.

[HiEPS-SS baseline, cross-validation and tie sensitivity](selection/README.md)
