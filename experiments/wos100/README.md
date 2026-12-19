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
