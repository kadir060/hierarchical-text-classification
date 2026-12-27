# HGCLR: original and Turkish versions

[HGCLR](https://aclanthology.org/2022.acl-long.491/) (Wang et al., ACL 2022) trains a BERT classifier with a contrastive loss. A graph encoder reads the label tree and selects the tokens that matter for the gold labels, which gives a second, label-aware view of each document. We reimplemented it from the paper and compare two versions.

| Version | Text encoder | Graph encoder |
| --- | --- | --- |
| original | bert-base-uncased | Graphormer layer, random start, 8 heads |
| turkish | dbmdz/bert-base-turkish-cased (BERTurk) | Same layer and tree biases, started from BERTurk's first layer |

## Results

Full test sets, seed 42, 18,000 training documents, first 256 tokens, 5 epochs. The better version is in bold.

| Dataset | Language | Labels | Original Micro / Macro-F1 | Turkish Micro / Macro-F1 | Micro-F1 difference (95% interval) |
| --- | --- | ---: | --- | --- | --- |
| Interpress | Turkish | 26 | 43.8 / 36.6 | **65.8 / 63.9** | +22.0 (+21.6 to +22.4) |
| DergiPark TR | Turkish | 2,182 | 36.5 / 0.6 | **46.7 / 1.5** | +10.1 (+9.4 to +10.9) |
| WOS supervised | English | 141 | **83.0 / 73.3** | 74.0 / 56.8 | -9.0 (-10.0 to -8.1) |
| DergiPark EN | English | 2,182 | **46.0 / 1.4** | 42.1 / 0.9 | -3.9 (-4.6 to -3.2) |

- The version whose encoder matches the text language wins on all four datasets. The two DergiPark sets hold the same articles in both languages, so there the direction changes with the language alone.
- Both parts change together, so the results do not show how much the Turkish graph encoder adds over the Turkish text encoder.
- Intervals are paired bootstraps over test documents. They do not cover the variation between training seeds, since every model was trained once.

See [results.csv](../experiments/hgclr/results.csv) for exact match, valid path and abstention rates and pilot_100 scores, and [differences.csv](../experiments/hgclr/differences.csv).

## Limits

- **Short training.** The settings fit a 4 GB laptop GPU. The paper uses all training data, 512 tokens and early stopping. Original HGCLR on Interpress was still gaining about 3 points per epoch at the end, so longer training may narrow that gap.
- **DergiPark Macro-F1 is close to zero.** Macro-F1 averages over all 2,182 labels and only 1,500 of them occur in the 18,000 training articles. The models learn broad fields and few narrow ones.
- **HGCLR does not clearly beat a simple baseline here.** A top-down TF-IDF and linear SVM classifier, trained on the full training sets (code not in this repository), reaches 82.0 / 74.4 on WOS, 45.9 / 3.3 on DergiPark TR and 46.0 / 3.5 on DergiPark EN. It saw two to four times more documents, so this is not a like-for-like comparison.
- Scores are not comparable with the HGCLR paper, which uses another WOS split.

## Differences from the paper

The same changes apply to both versions.

- **Settings scaled by label count.** The paper tuned the token threshold and loss weights on WOS with 141 labels. We multiply the threshold by 141/k and sum the classification loss over labels before dividing by 141, so WOS is unchanged. At the unscaled threshold only 0.6% of DergiPark tokens were kept.
- **Classifier starts at the training label frequencies.** With every label starting at 50%, the first DergiPark epoch was spent learning that labels are rare. All documents collapsed to one representation and nothing was predicted.

A label is predicted above a probability of 0.5, as in the paper. A label without its parent counts as an invalid path.

## Run

Build the datasets first ([guide](datasets.md)), then:

```bash
python -m pip install -e ".[hgclr]"
python -m experiments.hgclr.run_all data/processed results/hgclr
python -m experiments.hgclr.compare data/processed results/hgclr
```

All eight runs take about 10 hours on an RTX 3050 Ti Laptop GPU with 4 GB. Finished runs are skipped on a restart. For one run with other settings see `python -m htc.methods.hgclr --help`. Models and predictions stay local.
