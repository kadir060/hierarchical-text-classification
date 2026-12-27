# HiEPS V4 independent evaluation

The six policies were recorded before opening test scores ([plans](../pilot/), commit 7a044a0). Each dataset contributes 100 unseen holdout examples. DergiPark TR and EN are translations of the same 100 articles. The primary summary here is the unweighted mean of six within-dataset Micro-F1 scores. Counts and times are summed. All scores below are percentages, differences are percentage points.

![Pilot and holdout differences and replay time](comparison.png)

## Results for the report

|Policy|Pilot|Holdout|Change vs Full [95% CI]|Macro-F1|Exact /600|Abstentions|Calls|Minutes|Saved|
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
|Full PVV|53.47|55.70|reference|18.14|242|4|20,639|352.3|0%|
|HiEPS-SS|54.45|54.40|−1.29 [−2.86, 0.23]|18.50|244|6|12,702|217.2|38.3%|
|AP original|52.45|55.18|−0.51 [−1.40, 0.27]|17.91|240|4|13,664|224.0|36.4%|
|AP tuned|53.78|55.82|+0.13 [−0.75, 1.02]|18.24|243|4|13,694|225.4|36.0%|
|212|54.29|53.78|−1.91 [−3.80, −0.06]|17.74|236|6|9,497|129.3|63.3%|
|214|54.47|54.30|−1.40 [−3.09, 0.29]|17.79|240|5|12,293|213.4|39.4%|

|Dataset|Full|SS|AP original|AP tuned|212|214|
|---|---:|---:|---:|---:|---:|---:|
|WOS|68.00|**70.00**|65.50|68.00|65.50|69.00|
|DBpedia|92.00|92.33|92.00|**93.00**|92.67|**93.00**|
|Amazon|60.91|**61.93**|60.58|60.91|59.18|57.48|
|Interpress|44.22|42.21|**44.72**|43.22|41.41|41.21|
|DergiPark TR|**35.07**|32.21|34.46|33.96|30.60|31.72|
|DergiPark EN|33.96|27.75|33.84|**35.85**|33.33|33.40|

## Hypotheses and interpretation

1. **Early exit reduces generation cost.** Supported on these traces. Original AP stopped before all eight strategies 403 times and tuned AP 396 times. Tuned AP exited after 2, 3, 5 and 8 strategies on 206, 162, 28 and 204 documents. It changed 19 Full decisions, gained six exact paths and lost five. Its savings fell from 39.18% on pilot to 36.02% on holdout. The interval allows a modest decrease in Micro-F1. No non-inferiority margin was registered.
2. **Ordering improves AP.** The mean advantage over original AP shrank from 1.34 points to 0.64 [−0.42, 1.79]. Tuned AP used 30 extra calls and 1.35 more minutes. A speed advantage was absent and the quality advantage remains uncertain. The tuned order is flatten, parent, BFS, path, DFS singles. In both orders, a strict majority of all strategies attempted is required, counting ambiguous paths as no vote. Otherwise fall back to Full PVV.
3. **Static subsets retain quality.** Pilot gains vs Full reversed on holdout for 212 (+0.82 to −1.91) and 214 (+1.00 to −1.40). Their savings reproduced to within 0.05 points. Mask 212 uses BFS single, flatten single and both parent strategies. Adding path_all (214) costs 84.04 minutes for an estimated 0.52 points [−0.79, 1.90]. Mask 212 is the lowest-cost option and its unadjusted interval vs Full falls below zero. It lost 4.48 points on DergiPark TR. Mask 214 lost 3.43 on Amazon. Neither is a universal substitute.
4. **Dataset-specific selection improves Full.** SS gained 0.98 points on pilot but lost 1.29 on holdout. It achieved the highest observed mean Macro-F1 and exact count. Exact path matches ignore partial label credit. SS improved WOS, Amazon and DBpedia while losing 6.21 points on DergiPark EN, where pilot selection retained only BFS single. Use the eight-strategy initial pool throughout, including Amazon.
5. **Language and hierarchy.** Full scored 1.11 points higher on paired TR than EN [−6.64, 8.77]. All six paired language intervals include zero. DergiPark consumed 84.2% of Full time. Its 2,182 nodes, depth, topic distribution and text lengths vary together. These observations cannot isolate a causal taxonomy-size effect. The two language samples each have 100 examples, so interpret Macro-F1 cautiously.

Full improved 2.22 points between samples, driven largely by DergiPark TR (+8.89) and EN (+6.59), while WOS fell six. Compare each method against Full within the same split. Absolute shifts between splits can reflect sample difficulty. Keep all six policies unchanged for reporting.

## Protocol and limits

One Qwen2.5-14B-Instruct V4 run generated 4,800 strategy outputs with zero malformed or capped calls. CPU replay sums only calls used by each policy. The 352.26 minutes are generation time. The five alternatives are counterfactual estimates on the same calls. They exclude initialization, Drive overhead, queueing and restarts. A100 40 GB and 80 GB sessions contributed to the archive. Token and call counts supplement timing. No compute-unit or end-to-end latency claims are inferred.

Interpress item 24 exceeded 8,192 tokens. The [recovery script](../../notebooks/recover_interpress.py) preserved the first 523 examples and generated 764 calls for the remaining 77. Only this item used an extended 32,768-token context (peak input 17,668). The primary analysis includes it. Omitting it changes every mean difference vs Full by less than 0.01 points and preserves rank. The auditor restricts this exception to the named run, item and recovery metadata.

Paired percentile bootstrap intervals use 10,000 draws, seed 42. Recompute Micro-F1 from resampled label counts per dataset, then average. Methods share indices and aligned DergiPark articles share indices across languages. Intervals cover sampling variability conditional on these model outputs. They omit decoding and training variance and have no multiple-comparison correction. Treat pairwise findings as exploratory. Pilot selection used no holdout sweep.

## Reproduction and tables

With the matching private notebook and recovered archive in results/, run from the repository root with NumPy and Matplotlib installed.

```sh
python -m experiments.holdout.analyze
python -m experiments.holdout.plot
python -m unittest discover -s tests -p test_holdout_results.py
```

Both frozen audits check 600 predictions each. Replay checks Micro-F1, exact, abstentions, calls and time against those audits. [Scores, pilot shifts and token costs](comparison.csv) · [All paired contrasts](contrasts.csv) · [Exit counts](exits.csv) · [Long-item sensitivity and paired language differences](sensitivity.csv).
