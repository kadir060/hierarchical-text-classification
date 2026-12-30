# Hierarchical long-text detection: project report

Working report and evidence notes for the team. The HGCLR results below are supplemented by the [HiEPS protocol](hieps.md), [research log](research_log.md) and [independent evaluation](../experiments/holdout/README.md).

## Summary

- We trained HGCLR in its original form and in a Turkish form on four datasets, two Turkish and two English. The version whose BERT matches the language of the text wins on all four.
- On Turkish news the Turkish version reaches 65.8% Micro-F1, against 43.8% for the original.
- All models had short training on part of the data. A simple TF-IDF classifier trained on all data gets similar Micro-F1 on WOS and DergiPark, and higher Macro-F1.
- A local web application classifies pasted text and live articles, collects corrections and shows statistics. Its live news predictions are still weak.

## Task

Given a long text, predict its path in a category tree, for example Ekonomi, İş Dünyası ve Finans > Ticaret. The course also asks for an application that connects to platforms such as news providers, predicts in real time, accepts feedback on mistakes and reports statistics.

## Data

| Dataset | Content | Labels per level | Train | Development | Test |
| --- | --- | --- | ---: | ---: | ---: |
| Interpress | Turkish press articles | 9 / 17 | 196,531 | 21,836 | 54,479 |
| DergiPark TR | Turkish abstracts | 23 / 216 / 1,943 | 77,472 | 5,797 | 9,936 |
| DergiPark EN | The same articles in English | 23 / 216 / 1,943 | 77,472 | 5,797 | 9,936 |
| WOS supervised | English abstracts | 7 / 134 | 38,014 | 4,223 | 4,698 |

Every test document has one correct path. WOS had no usable training split: a random split of the original file puts 70% of the HiEPS evaluation abstracts into training. `wos_supervised` removes that overlap. See [datasets.md](datasets.md#wos-supervised-release).

DBpedia and Amazon were not used because their releases here contain evaluation documents only. The RCV1 article texts require separate access, and the crawled TRT Haber articles have no labels.

## Method

[HGCLR](https://aclanthology.org/2022.acl-long.491/) (Wang et al., ACL 2022) encodes the text with BERT and the label tree with a graph encoder. The graph encoder selects the tokens that matter for the correct labels. A contrastive loss then pulls the full text and its selected tokens together. Only the text encoder and classifier are needed for prediction.

| Version | Text encoder | Graph encoder |
| --- | --- | --- |
| original | bert-base-uncased | Graphormer layer with a random start |
| turkish | BERTurk (dbmdz/bert-base-turkish-cased) | The same layer, started from BERTurk's first layer |

Both versions use the same 18,000 training documents per dataset, the first 256 tokens, 5 epochs and seed 42. The epoch with the best development Macro-F1 is tested on the full test set. The eight runs took about 10 hours on a 4 GB laptop GPU.

We changed two things for large label sets, in both versions. Loss and token threshold are scaled by the number of labels, and each label starts at its training frequency. Without the second change the first DergiPark epoch produced no predictions. Details are in [hgclr.md](hgclr.md#differences-from-the-paper).

## Results

Scores in percent on the full test sets. The difference is Turkish minus original.

| Dataset | Original Micro / Macro-F1 | Turkish Micro / Macro-F1 | Micro-F1 difference (95% interval) |
| --- | --- | --- | --- |
| Interpress | 43.8 / 36.6 | **65.8 / 63.9** | +22.0 (+21.6 to +22.4) |
| DergiPark TR | 36.5 / 0.6 | **46.7 / 1.5** | +10.1 (+9.4 to +10.9) |
| WOS supervised | **83.0 / 73.3** | 74.0 / 56.8 | -9.0 (-10.0 to -8.1) |
| DergiPark EN | **46.0 / 1.4** | 42.1 / 0.9 | -3.9 (-4.6 to -3.2) |

F1 falls at each deeper level:

| Dataset | Version | Level 1 | Level 2 | Level 3 | Labels ever predicted |
| --- | --- | ---: | ---: | ---: | ---: |
| Interpress | original | 50.0 | 36.7 | | 24 of 26 |
| Interpress | turkish | 69.6 | 61.9 | | 26 of 26 |
| DergiPark TR | original | 56.2 | 20.6 | 9.3 | 41 of 2,182 |
| DergiPark TR | turkish | 66.7 | 34.4 | 15.3 | 100 of 2,182 |
| WOS supervised | original | 88.6 | 77.2 | | 137 of 141 |
| WOS supervised | turkish | 83.1 | 63.4 | | 123 of 141 |
| DergiPark EN | original | 64.9 | 34.2 | 17.8 | 91 of 2,182 |
| DergiPark EN | turkish | 61.5 | 29.2 | 13.7 | 60 of 2,182 |

On DergiPark the models use at most 100 of the 2,182 labels, which explains the Macro-F1 near zero.

### Simple baseline

Top-down TF-IDF with linear SVMs, trained on the full training sets. The code is not in this repository.

| Dataset | Training documents | Micro-F1 | Macro-F1 |
| --- | ---: | ---: | ---: |
| WOS supervised | 38,014 | 82.0 | 74.4 |
| DergiPark TR | 77,472 | 45.9 | 3.3 |
| DergiPark EN | 77,472 | 46.0 | 3.5 |

It saw two to four times more documents than HGCLR, so this does not show which method is better. It does show that these HGCLR runs are not yet a strong result by themselves. The baseline was not scored on Interpress.

## HiEPS V4 independent evaluation

The six policies were frozen before scoring the independent split. Each of six datasets contributed 100 inputs. DergiPark TR and EN share article IDs, so the 600 inputs include paired translations. The reported score averages the six dataset Micro-F1 scores with equal weight. The Qwen2.5-14B-Instruct experiment recorded eight strategy outputs per input. Replaying the policies on these outputs estimates generation time from the calls each policy would use.

| Policy | Pilot Micro-F1 (%) | Holdout Micro-F1 (%) | Calls | Generation minutes | Time saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full PVV | 53.47 | 55.70 | 20,639 | 352.3 | 0% |
| HiEPS-SS | 54.45 | 54.40 | 12,702 | 217.2 | 38.3% |
| AP Original | 52.45 | 55.18 | 13,664 | 224.0 | 36.4% |
| AP Optimized | 53.78 | 55.82 | 13,694 | 225.4 | 36.0% |
| Static 212 | 54.29 | 53.78 | 9,497 | 129.3 | 63.3% |
| Static 214 | 54.47 | 54.30 | 12,293 | 213.4 | 39.4% |

AP Optimized checks for a strict majority after each of two through five single strategies in a pilot-selected order. Unresolved examples use all eight strategies with path-valid voting. Its estimated difference from Full was +0.13 percentage points (paired 95% interval −0.75 to +1.02). The data support a time saving, while the direction of the score difference remains uncertain. Static 212 saved the most time and lost 1.91 points (−3.80 to −0.06). These estimates use unrounded scores. See the [dataset breakdown and sensitivity checks](../experiments/holdout/README.md). HGCLR used separate evaluation splits, so the tables cannot establish a head-to-head ranking.

## Application

The [web application](app.md) covers the course requirements:

| Requirement | Implementation |
| --- | --- |
| Real-time predictions | Paste a text and get its category path with confidence. Long texts are read in parts |
| Connected platforms | New articles from TRT Haber, Anadolu Ajansı and arXiv every 5 minutes |
| Feedback | Correct and Wrong buttons with a picker for the right category |
| Statistics and reports | Categories, confidence, length, reported mistakes and a CSV report |
| Optional extra | Short extractive summary |

The earlier HGCLR browser check used trained models. On short test articles it gives the same categories as the experiments. On 10 live Turkish articles it labeled 7 as Ekonomi and a football story as Ticaret. The Interpress model finds 85% of Spor articles in its own test set but only 29% of Siyasi and Aktüel, and agency news differs from the press clippings used in training.

### Live inference and verification notes

The browser sends the selected text to FastAPI. HGCLR uses a local checkpoint. Opting into HiEPS sends the text through OpenRouter with a server-side key. The default hosted model is Qwen2.5-72B-Instruct. Model choice, context limits and output parsing differ from the 14B study. The recorded time savings do not predict API charges.

Single-policy AP can stop during inference. Compare All shares one execution of eight strategies and simulates the AP exits. The trace shows proposals, skipped strategies, latency and reported usage. Parallel calls overlap. HGCLR shows a final-label score and HiEPS shows strategy support. Matching predictions alone cannot establish correctness.

SQLite stores prediction metadata and feedback. Full manual text requires private-mode opt-in. Clearing manual history preserves news and daily usage counts. Avoid confidential inputs and feedback. Status distinguishes configuration from the last request outcome. The daily limit counts logical calls, so transport retries and token lengths still affect resource use.

### OpenRouter application checks, 30 December 2026

We used the six [Load Example texts](../htc/app/static/index.html) with qwen/qwen-2.5-72b-instruct through the local FastAPI classification endpoint. The [13 successful runs](openrouter_smoke.csv) after the context fix used 141 logical calls and reported USD 0.225651 in total. These figures exclude diagnostic requests, earlier failures and previous trials. Elapsed time covers the classification request inside the service. Parallel calls can overlap.

| AP Optimized example | Strategies | Calls | Seconds | Reported USD |
| --- | ---: | ---: | ---: | ---: |
| dergipark_tr | 3 | 21 | 21.129 | 0.064183 |
| dergipark_en | 2 | 6 | 5.540 | 0.008370 |
| amazon | 2 | 4 | 1.874 | 0.002240 |
| dbpedia | 2 | 4 | 2.048 | 0.000825 |
| wos | 8 | 11 | 4.270 | 0.003964 |
| interpress | 2 | 3 | 0.881 | 0.000243 |

All six examples yielded valid paths. WOS required the full eight-strategy vote. On Interpress, all six separately executed policies returned Spor → Spor. AP Optimized took 0.881 s and USD 0.000243 versus 2.761 s and USD 0.001464 for Full. One input per dataset cannot estimate accuracy, typical latency or general savings.

Compare All returned six valid paths on each of Interpress and DergiPark TR. The CSV shows the Full prediction and shared cost for these runs. The other five decisions reused the same outputs.

**Failure and recovery.** A Turkish DergiPark menu exceeded the 32,768-token context limit. The application now estimates prompt size more conservatively and splits oversized menus recursively when the provider rejects them. This preserves the input text but can change choices and increase calls. The Turkish example required 21 calls for AP Optimized and 40 for Compare All. Separately, the football news sample produced no proposals under Amazon product categories. Dataset descriptions and matched examples help users choose the appropriate taxonomy.

**Remaining verification.** The browser comparison used test doubles for HGCLR. The team still needs to test both real models together with the matching checkpoint on the presentation computer.

## Limits

- Each model was trained once, so we do not know how much scores vary between seeds. The intervals cover the choice of test documents only.
- Both encoders change together in the Turkish version. We cannot say how much the Turkish graph encoder adds by itself.
- Training was short. The original version was still improving on Interpress, so its gap may shrink with more training.
- Models read only the first 256 tokens during training and testing. The application reads up to about 3,000 tokens, but that was not evaluated separately.
- Scores are not comparable with the HGCLR paper, which uses another WOS split.

## Next steps

1. Train on all documents with 512 tokens on a larger GPU, then compare with TF-IDF on equal data.
2. Separate the two changes: BERTurk with the original graph encoder.
3. Repeat the main runs with other seeds.
4. Collect corrections in the application and use them to adapt the news model to live articles.

## Reproduce

Follow [hgclr.md](hgclr.md#run) for training and comparison and [app.md](app.md) for the application. Exact scores are in [results.csv](../experiments/hgclr/results.csv) and [differences.csv](../experiments/hgclr/differences.csv). Trained models and article texts are not in this repository.
