# Web application

A local page that classifies long documents into the shared hierarchies with trained [HGCLR runs](hgclr.md).

```bash
python -m pip install -e ".[app,hgclr]"
python -m htc.app --runs results/hgclr --data data/processed
```

Open http://localhost:8000. `--runs` must contain at least one finished run (a folder with metrics.json and model.pt). New runs appear without a restart. Use `--device cuda` for a GPU and `--minutes 0` to turn off automatic provider checks.

| Project requirement | Where |
| --- | --- |
| Real-time hierarchical predictions | Classify tab, with the three likeliest categories per level |
| Long documents | Text is read in windows of the training length (up to 12) and probabilities are averaged by window length |
| Connected platforms | News tab. TRT Haber and Anadolu Ajansı use the Interpress labels, arXiv uses the WOS labels |
| Feedback on misclassified text | Correct and Wrong buttons on every prediction, with a picker for the right category |
| Analytics and reports | Analytics tab with filters, reported mistakes and a CSV report |
| Extra feature | Extractive summary of the pasted text |

## Behavior

- The prediction follows the likeliest child from the root, so it is always a valid path. For DergiPark it stops at a category when no child reaches 50%. This differs from the 0.5 threshold per label behind the reported test scores.
- Providers are checked every 5 minutes, at most 5 new articles each. The reader checks robots.txt before every article, sends at most one request per second to a host and only follows links on the provider's own site.
- A provider uses the finished run with the highest test Micro-F1 for its label set. Provider articles are newer than the training data and arXiv covers fields that WOS does not, so expect lower accuracy than on the test sets. In a check with 10 live Turkish articles, a football story was labeled Ticaret and most others Ekonomi. On its own test set the Turkish news model finds 85% of Spor but only 29% of Siyasi and Aktüel articles.
- Everything is stored in one SQLite file (results/app.sqlite). Pasted text is kept in full so corrections can become training data. For provider articles only the link, title, prediction and first 280 characters are kept, because the text is copyrighted.
- Accuracy in the Analytics tab covers rated predictions only. Users choose what to rate, so it is not an estimate of model accuracy.
- The server listens on this computer only and has no login. Add authentication before exposing it.

## Test

```bash
python -m pip install httpx
python -m unittest discover -s tests -p test_app.py
```
