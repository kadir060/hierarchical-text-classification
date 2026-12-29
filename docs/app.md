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
- Everything is stored in one SQLite file (results/app.sqlite). Pasted text is kept in full so corrections can become training data. For provider articles only the link, title, prediction and first 280 characters are kept, because the text is copyrighted.
- Accuracy in the Analytics tab covers rated predictions only. Users choose what to rate, so it is not an estimate of model accuracy.
- The server listens on this computer only. See [Open the page to others](#open-the-page-to-others) before exposing it.

## HiEPS with a hosted language model

The Classify page runs HGCLR and HiEPS side by side. Hosted HiEPS also works with a taxonomy alone. External calls require explicit checkbox selection. HiEPS needs an [OpenRouter](https://openrouter.ai) key in a file named `.env` in the repository root. Git ignores this file.

```
OPENROUTER_API_KEY=...
APP_PASSWORD=...
LLM_DAILY_CALLS=300
```

`LLM_MODEL` and `LLM_URL` are optional and accept any service with the same chat format. Start the app from the repository root as above and install NumPy.

- The prompts, strategies and voting come from the V4 study. The app uses the tuned early exit policy: it runs two strategies and adds more only while they disagree. A short news text usually needs 3 calls and about 1 second.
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
- Classify supports HGCLR and optional hosted HiEPS. To enable live HiEPS, install the hieps extra and start with `HIEPS_LIVE=1 python -m htc.app --minutes 0` on a suitable CUDA machine. The first request loads Qwen2.5-14B-Instruct in BF16. AP Optimized and AP Original now stop during generation. Compare all runs every strategy and simulates exit decisions. New texts use the normal 8192-token context and are never silently truncated by HiEPS. HiEPS uses a temporary directory and does not write to HGCLR feedback storage.
- The application serves document text in replay mode. Always use `--public` when the page is reachable from outside.

## Setup by feature

Run all commands from a checkout of main, with the virtual environment activated. Git contains the app, frozen policies and aggregate tables. The data, local SQLite history, model checkpoints and private experiment archives stay outside Git.

| Feature | Required local files or setup |
| --- | --- |
| Overview, Experiments, HGCLR benchmarks | Only the app extra |
| Taxonomy | data/processed/&lt;dataset&gt;/taxonomy.json |
| Prediction replay | Six taxonomies and both private results files listed above |
| Live HGCLR and provider classification | Install the app and hgclr extras. Put each trusted model.pt and metrics.json pair under results/hgclr/&lt;run&gt;/ with the corresponding processed taxonomy. WOS uses wos_supervised here. |
| Live HiEPS | A matching taxonomy and a BF16-capable CUDA machine with enough free VRAM. The app uses the six HiEPS names, including wos. |

The project owner can provide strata-taxonomies.zip for taxonomy and live HiEPS, or strata-replay-private.zip for all six taxonomies plus 600 local replay documents. Only share the replay bundle with authorized project participants. Extract one bundle into the repository root, keeping data/ and results/ in place. Avoid replacing existing taxonomies from another version. Restart the server and open Prediction replay. WOS document 5 should show two strategies for AP Optimized.

### Live HiEPS

Use an NVIDIA GPU host with a compatible CUDA build of PyTorch. The experiment used A100 GPUs and a 35 GiB free-memory preflight. The first request needs access to the pinned Qwen model or its local cache. Only install model extras on the inference host.

```bash
python -m pip install -e ".[app,hieps]"
python -c "import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.cuda.get_device_name(), round(torch.cuda.mem_get_info()[0]/2**30,1), 'GiB free')"
HIEPS_LIVE=1 python -m htc.app --minutes 0
```

PowerShell users can set `$env:HIEPS_LIVE = "1"` before starting Python. Choose Classify, HiEPS V4 and a dataset, enter at least 20 characters and click Run HiEPS. Use WOS or Interpress for a short first request. The environment flag controls HiEPS, while --device applies to HGCLR.

To use a remote GPU without exposing the private site, start the app on that host and run `ssh -N -L 8001:127.0.0.1:8000 user@gpu-host` on your laptop. Substitute your SSH account and host. Open http://127.0.0.1:8001. For Colab use the interactive notebook workflow below.


### Interactive Colab demo

1. In the repo root run `python notebooks/build_live.py` with the six taxonomy files installed. The private `results/Strata_Live_HiEPS.ipynb` includes code, taxonomy files, aggregate CSVs and frozen choices. No holdout texts, checkpoints or API keys are bundled. Rebuild after changes.
2. On the laptop run `python -m htc.app --minutes 0 --port 8000`. Leave this terminal open. The pairing button uses exactly http://127.0.0.1:8000. No CUDA or public tunnel is needed on the laptop.
3. Upload that notebook to a paid Colab runtime with positive compute units. Follow [Colab usage rules](https://research.google.com/colaboratory/faq.html#limitations-and-restrictions). Use the GPU check first. Run setup, unpack, model load and the one-document test in order. The demo requires active notebook interaction.
4. Run the pairing cell and press its button. In the new local tab enter the 16-character code shown in that notebook output within two minutes. Use only your own trusted notebook. The browser checks the opener and origin, then uses a dedicated MessageChannel. The pairing code stays in the browser. Each submitted text goes to Colab. No raw HTML responses or arbitrary command callbacks are supported.
5. Select a dataset and AP Optimized. Check the executed strategy order, call count and host time. A strategy may use multiple calls. For a controlled comparison use the same input with Compare all. Early exit requires a strict majority over attempted single strategies at stages 2–5. Otherwise the three remaining strategies run once and PVV uses all eight. The API retains the comparison default for clients omitting policy.
6. Keep both tabs open. If browser policy blocks pairing, use the optional embedded Strata cell or the notebook-only test. The embedded site runs on the Colab loopback interface via Google's notebook output. Use the same GPU without reloading. Disconnecting the paired tab does not cancel an active generation or release the runtime. Delete the runtime to stop billing.

Offline verification with IPython, FastAPI and Uvicorn installed uses `python notebooks/check_live.py`. This mocks generation and Colab APIs. It does not validate real GPU speed, tokenization or hosted browser permissions.
