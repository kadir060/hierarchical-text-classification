# V4 development pilot

Qwen2.5-14B-Instruct, 100 examples in each of six datasets, 4,800 strategy outputs and 20,444 recorded calls. This is a separate run from the earlier WOS reproduction. All comparisons use path-valid voting or the specified early exit. No independent test data were used.

![Pilot frontier and uncertainty](pareto.png)

## Report notes

The arithmetic mean gives each dataset equal weight. Exact counts and generation minutes are totals over 600 examples. Savings simulate running each method alone from cached call times. They exclude loading and interruptions and cannot establish Colab billing or live latency.

|Method|Mean Micro-F1 %|Exact|Minutes|Saved %|95% interval for change vs Full, pp|
|---|---:|---:|---:|---:|---:|
|Full|53.47|240|347.4|0|reference|
|214|54.47|247|210.6|39.4|−0.69 to 2.74|
|212|54.29|243|127.5|63.3|−1.20 to 2.81|
|216|53.09|236|98.3|71.7|−2.23 to 1.47|
|HiEPS-SS|54.45|242|215.3|38.0|−0.51 to 2.44|
|AP original|52.45|235|209.7|39.7|−1.92 to −0.26|
|AP tuned|53.78|242|211.3|39.2|−0.48 to 1.18|

Each mask is a sum of bits in repository strategy order. Mask 212 uses bfs_single, flatten_single, parent_single and parent_all. Adding path_all gives 214 and costs 83 extra minutes for a 0.18 point mean gain. Mask 216 swaps bfs_single for dfs_single in 212. SS uses dataset-specific development selection starting with all eight strategies.

|Dataset|Full %|212 %|214 %|Highest scoring static mask on this pilot|Score %|
|---|---:|---:|---:|---:|---:|
|WOS|74.00|71.00|74.00|110|75.50|
|DBpedia|89.67|90.67|90.67|216|91.67|
|Amazon|58.12|60.42|59.79|198|60.76|
|Interpress|45.50|47.50|48.50|228|49.50|
|DergiPark TR|26.19|28.19|26.72|196|29.28|
|DergiPark EN|27.38|27.97|27.15|78|31.76|

214 corrected 18 full-path errors and lost 11 previously correct paths. 212 gained 21 and lost 18, including seven losses on WOS. Differences in exact matches and Micro-F1 can have opposite signs because partially correct paths earn label credit.

* DergiPark used 84% of Full generation time. The correct path was absent from all proposals on 60 TR and 67 EN examples. It was offered but lost on another 34 and 26. Voting alone cannot recover a missing candidate. Across 100 examples, path_all produced 5,957 TR and 2,447 EN options. Investigate chunk-level proposal volume and candidate recall together. Language alone cannot explain causality from this comparison.
* Interpress had 46 wrong roots and 17 further errors below a correct root. Seven reciprocal Bilişim and Teknoloji confusions warrant reviewing the category definitions. Labels were left unchanged.
* Amazon accounted for all five Full abstentions. Indices 11, 22, 31, 49 and 73 had zero proposals after 11 calls each. Retain these examples in evaluation. 214 and 212 increased abstentions to six and eight.
* Original AP starts with path, DFS, flatten, BFS and parent singles. The tuned order uses flatten, parent, BFS, path and DFS singles. At stages 2, 3, 5 and 8 it stopped on 199, 158, 35 and 208 examples, with 127, 68, 11 and 36 exact matches respectively. Later groups contain harder cases. A3 matched all Full decisions while saving 7.53%.

## Interpretation and next decision

[Common grid](common.csv) covers 255 nonempty subsets, 120 progressive permutations and A2/A3. [Frontiers](frontier.csv) maximize Micro-F1 at increasing generation time. [Winners](winners.csv) are exploratory. SS varies by dataset and sits outside the common grid.

[Comparisons](comparison.csv) use 10,000 paired percentile bootstrap replicates with seed 42. Resample within datasets and recompute Micro-F1 from counts. Share draws across methods and across aligned TR/EN article IDs. Intervals condition on fixed choices and omit search uncertainty. The same pilot informed tuning and scoring, so these results establish neither superiority nor equivalence.

Before opening independent labels, agree on a primary metric, allowable dataset losses, methods and tie rules. Consider Full and SS as references, 214 for consistency, 212 for cost and both AP orders to isolate ordering effects. Keep 216 optional for a stricter time budget. Freeze the SS masks and AP order before testing. Score all methods from one shared eight-strategy run.

## Reproduce locally

Use the original private pilot ZIP and matching notebook inputs. Install NumPy and Matplotlib alongside repository dependencies. From the repository root run

```sh
python -m experiments.prompt.audit results/compare-efeab424db79-pilot_100-V4.zip --sweep --out results/pilot_v4
python -m experiments.pilot.analyze
python -m experiments.pilot.plot
python -m unittest discover -s tests -p test_pilot.py
```

[Exit counts](exits.csv), [routing](routing.csv), [errors](errors.csv), [confusions](confusions.csv) and [indexed cases](cases.csv) support the diagnostics. Cases omit document text. Source archives remain local.
