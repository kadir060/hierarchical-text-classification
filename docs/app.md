# Web application

Strata combines the [HiEPS holdout](../experiments/holdout/README.md) with the existing [HGCLR service](hgclr.md). Run from the repository root. The overview and research tables use committed aggregates. No weights are required to view these pages.

```bash
python -m pip install -e ".[app,hgclr]"
python -m htc.app --runs results/hgclr --data data/processed --minutes 0
```

Open http://localhost:8000. For live HGCLR, `--runs` must contain at least one finished run (a folder with metrics.json and model.pt). New runs appear without a restart. Use `--device cuda` for a GPU and `--minutes 0` to turn off automatic provider checks.

| Project requirement | Where |
| --- | --- |
| Real-time hierarchical predictions | Classify tab, with the three likeliest categories per level |
| Long documents | Text is read in windows of the training length (up to 12) and probabilities are averaged by window length |
| Connected platforms | News tab. TRT Haber and Anadolu Ajansı use the Interpress labels, arXiv uses the WOS labels |
| Feedback on misclassified text | Correct and Wrong buttons on every prediction, with a picker for the right category |
| Analytics and reports | Analytics tab with filters, reported mistakes and a CSV report |
| Extra features | Summary and named entities by a language model, or an extractive summary without one |

## Behavior

- The prediction follows the likeliest child from the root, so it is always a valid path. For DergiPark it stops at a category when no child reaches 50%. This differs from the 0.5 threshold per label behind the reported test scores.
- Providers are checked every 5 minutes, at most 5 new articles each. The reader checks robots.txt before every article, sends at most one request per second to a host and only follows links on the provider's own site.
- A provider uses the finished run with the highest test Micro-F1 for its label set. Provider articles are newer than the training data and arXiv covers fields that WOS does not, so expect lower accuracy than on the test sets. In a check with 10 live Turkish articles, a football story was labeled Ticaret and most others Ekonomi. On its own test set the Turkish news model finds 85% of Spor but only 29% of Siyasi and Aktüel articles.
- Everything is stored in one SQLite file (results/app.sqlite). Manual predictions retain labels, policy, model, word count, timing and any feedback. Private users can opt in to saving the full input. Otherwise the title, excerpt and text are omitted. Public mode disables saving manual text and omits titles and notes from CSV exports. Earlier records remain until cleared. For provider articles only the link, title, prediction and first 280 characters are kept, because the text is copyrighted.
- Accuracy in the Analytics tab covers rated predictions only. Users choose what to rate, so it is not an estimate of model accuracy.
- The server listens on this computer only. See [Open the page to others](#open-the-page-to-others) before exposing it.

## HiEPS with a hosted language model

The Classify page runs HGCLR and HiEPS side by side. Hosted HiEPS also works with a taxonomy alone. External calls require explicit checkbox selection. HiEPS needs an [OpenRouter](https://openrouter.ai) key in a file named `.env` in the repository root. Git ignores this file.

```
OPENROUTER_API_KEY=...
APP_PASSWORD=...
LLM_DAILY_CALLS=300
```

`LLM_MODEL` optionally selects the OpenRouter model. Only the server reads the key. Start the app from the repository root as above and install NumPy.

- The prompts, strategies and voting come from the V4 study. AP Optimized is the default. See the policy guide below.
- Results can differ from the reported HiEPS scores. Those used Qwen2.5-14B, which OpenRouter does not offer, so the default here is Qwen2.5-72B. An API also cannot force valid category codes. An invalid reply is requested once more.
- The score shown for HiEPS is the share of strategies that proposed the final path. It is not a probability like the HGCLR confidence.
- Pasted text is sent to the model provider. Requests only go to providers that state they do not collect the text. Do not paste confidential documents.
- `LLM_DAILY_CALLS` limits calls per UTC day. Retries after a connection error are not counted separately.
- Entities that do not occur in the text are removed. The summary is not checked.

## Open the page to others

```bash
python -m htc.app --runs results/hgclr --public
```

`--public` needs an `APP_PASSWORD` of at least 8 characters. It hides the private replay documents and the API documentation. The browser asks for a user name and the password, and any user name works. The page still listens on localhost, so use a tunnel with HTTPS to reach it from outside.

## Test

```bash
python -m pip install httpx
python -m unittest discover -s tests -p test_app.py
```


## HiEPS workspace

- Overview filters the pilot and independent test by dataset. Export CSV downloads the current result rows. The early exit selector switches between both orders.
- Prediction replay uses the private files `results/HiEPS_holdout_100.ipynb` and `results/compare-262ca8712281-holdout_100-V4-recovered.zip` plus the processed taxonomies. It parses the notebook payload without executing cells. Keep these files private. WOS document 5 demonstrates a two-strategy exit. Reference labels are only used after prediction. Each row opens its decision trace.
- Experiments compares any pair with the published paired bootstrap intervals. HGCLR shows its own test splits separately. These are not matched comparisons against the HiEPS holdout.
- Taxonomy supports search and multiple parents. It uses `--data` and works without a trained checkpoint.
- Classify supports local HGCLR and OpenRouter HiEPS. The web app ignores HIEPS_LIVE and LLM_URL. The original Colab experiments remain separate.
- The application serves document text in replay mode. Always use `--public` when the page is reachable from outside.

## Setup by feature

Run all commands from a checkout of main, with the virtual environment activated. Git contains the app, frozen policies and aggregate tables. The data, local SQLite history, model checkpoints and private experiment archives stay outside Git.

| Feature | Required local files or setup |
| --- | --- |
| Overview, Experiments, HGCLR benchmarks | Only the app extra |
| Taxonomy | data/processed/&lt;dataset&gt;/taxonomy.json |
| Prediction replay | Six taxonomies and both private results files listed above |
| Live HGCLR and provider classification | Install the app and hgclr extras. Put each trusted model.pt and metrics.json pair under results/hgclr/&lt;run&gt;/ with the corresponding processed taxonomy. WOS uses wos_supervised here. |
| Live HiEPS | A matching taxonomy, internet access and a server-side OpenRouter key. |

The project owner can provide strata-taxonomies.zip for taxonomy and live HiEPS, or strata-replay-private.zip for all six taxonomies plus 600 local replay documents. Only share the replay bundle with authorized project participants. Extract one bundle into the repository root, keeping data/ and results/ in place. Avoid replacing existing taxonomies from another version. Restart the server and open Prediction replay. WOS document 5 should show two strategies for AP Optimized.

### Live policy guide

1. In Classify select a taxonomy and explicitly check HiEPS. For the same-text comparison also select HGCLR if a matching checkpoint is installed. Start with a short Interpress article.
2. Full runs eight strategies. SS uses the frozen dataset mask. Static 212 and 214 select fixed subsets. AP Original and AP Optimized check for a strict majority after two through five single strategies in their respective orders. If none emerges they run the remaining strategies and use path-valid voting.
3. Compare all runs each strategy once. Each method reuses those results. The AP exits and per-method call counts are hypothetical. The displayed total is for the shared run. Full supplies the logged prediction and feedback target.
4. Expand a trace step to inspect proposals, tokens, reported cost and timing. Parallel durations can overlap. One strategy can issue many requests, especially on DergiPark. The optional summary is a separate request. Check the remaining daily allowance before running comparisons.
5. System status reads local files and shows the last model request since startup. Configuration alone cannot verify the account balance or availability. Clear manual history deletes manual predictions and associated feedback after confirmation. The news feed, experiment files and daily quota remain intact.
