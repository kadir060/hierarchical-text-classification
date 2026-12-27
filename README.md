# Hierarchical text classification

A shared Python interface for running different classifiers on the same documents, taxonomy and ordered splits. The first milestone covers dataset validation and a working method example. WOS, DBpedia, Amazon, Interpress and paired DergiPark conversion is available. See [pending news inputs](docs/datasets.md#rcv1-v2-and-trt-haber). [Eight-strategy HiEPS inference and WOS replay](docs/hieps.md) are available.

## Strata web app

From the repository root with Python 3.11 or 3.12, create a fresh environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[app]"
python -m htc.app --minutes 0
```

Open [Strata](http://127.0.0.1:8000). On Windows PowerShell use `py -3.12 -m venv .venv` and `.\.venv\Scripts\Activate.ps1` for the first two lines. Dashboard and benchmark tables run without a GPU. See [private replay setup and live classification](docs/app.md#setup-by-feature).

## Run from a fresh clone

Use Python 3.11 or later. The core uses the standard library. Run these commands in the repository root. No model weights, network access or sibling repositories are needed.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m htc examples/toy
python -m htc examples/toy --demo pilot
python -m unittest discover -s tests -v
```

On Windows PowerShell activate with `.venv\Scripts\Activate.ps1`. For imports outside the repository, optionally run `python -m pip install -e .` (may download build tools).

Validation should report two documents and five nodes. The demo emits one JSON record per document in split order. It chooses the first parent when multiple parents exist. Its output is an interface example, not a benchmark.

## Add your method

1. Copy [the example](htc/methods/example.py) to a new module under `htc/methods/`. Keep model-specific dependencies and initialization in your module. Load weights once before the loop.
2. Implement `predict(item, nodes)`. Each input contains ID, text, language and optional title. Use the ID only to join results. Keep target paths and source metadata out of the model input.
3. Replace the import below with your module. Run from the repository root.

```python
import json
from htc.datasets import load_dataset
from htc.methods.example import predict

data = load_dataset("examples/toy")
for row in data.select("pilot"):
    paths = predict(row.features, data.nodes)
    print(json.dumps({"document_id": row.features.id, "predicted_paths": paths}))
```

4. Return a list of root-to-category ID sequences. Use an empty list for abstention. Keep raw responses separate from final predictions. Save results under `results/<method>/<run_id>/` with the dataset and taxonomy versions, split, model revision and seed.
5. Add a test under `tests/`. Reuse the same split order across methods. Document any limitations such as single-path output.

## Working with data

Read the [dataset contract](docs/datasets.md) before adding a source. The [synthetic fixture](examples/toy) exercises Turkish and English, multiple parents, multiple paths and mixed depth. The [loader](htc/datasets.py) checks the complete dataset before returning any rows.

Keep downloaded files in `data/raw/` and converted datasets in `data/processed/`. Both directories and experiment results are ignored. Share conversion code, small synthetic tests and reproducible manifests with teammates. Check source permissions before distributing real text.

## Run WOS locally

With the pinned [HiEPS source](docs/datasets.md#wos-evaluation-release) next to this checkout, run the conversion once from this repository root. Only Python is required.

```bash
python -m htc.adapters.wos ../HiEPS/data/wos
python -m htc data/processed/wos
WOS_SOURCE=../HiEPS/data/wos python -m unittest discover -s tests -v
```

To reuse the Colab pilot in your own classifier, replace the toy loader and loop with the following. Pass only features and the taxonomy into inference.

```python
from htc.datasets import load_dataset

data = load_dataset("data/processed/wos")
for row in data.select("pilot_100"):
    print(row.features.id, len(row.features.text))
    # predictions = your_model.predict(row.features, data.taxonomy)
```

Use `data.taxonomy.get_labels_by_level(2)` for flattened WOS candidates. See [taxonomy queries and split definitions](docs/datasets.md#taxonomy-manager).

To train a supervised method on WOS, use [the supervised release](docs/datasets.md#wos-supervised-release). It adds training data that does not overlap the evaluation documents.

The [project report](docs/report.md) summarizes the supervised experiments and the web application.

See [HGCLR in its original and Turkish versions](docs/hgclr.md) for supervised results on Interpress, DergiPark and WOS.

## Web application

Classify pasted text or live articles, correct mistakes and view statistics with [the application](docs/app.md).

## Rebuild the benchmarks on another computer

Clone the framework first. From its root, with the virtual environment active, run the following in bash or zsh. The first two commands are only needed if the sibling HiEPS checkout does not already exist.

```bash
git clone -c core.autocrlf=false https://github.com/MingxuanXia/HiEPS.git ../HiEPS
git -C ../HiEPS checkout --detach 41bf4bd4b39f23a8b28fb56323c1b68bf8926c06

for dataset in wos dbpedia amazon; do
    if [ ! -d "data/processed/$dataset" ]; then
        python -m "htc.adapters.$dataset" "../HiEPS/data/$dataset" || break
    fi
    python -m htc "data/processed/$dataset" || break
done
HIEPS_DATA=../HiEPS/data WOS_SOURCE=../HiEPS/data/wos python -m unittest discover -s tests -v
```

Each adapter checks the source release and verifies the converted output. The clone option keeps Git for Windows from changing line endings, which would fail the checksums. The data directories stay local. Use [the dataset guide](docs/datasets.md) for split definitions, Amazon label conventions and the separate Interpress audit.

## Interpress Turkish news

See [download instructions](docs/datasets.md#interpress-source-audit) and [mapping, cleaning rules and report text](docs/interpress.md). From the repository root, after downloading the original ZIP:

```bash
python -m htc.adapters.interpress data/raw/interpress/interpress.zip
python -m htc data/processed/interpress
INTERPRESS_DATA=data/processed/interpress python -m unittest discover -s tests -v
```

The converter pins the archive by SHA-256 and refuses to overwrite existing outputs. Use --output for a separate build. IDs and article data remain local. Run the large dataset checks with sufficient free memory and disk space.

## DergiPark paired single-path release

See [scenario E and setup](docs/dergipark.md#final-experiment-selection--scenario-e-only) for source downloads, optional conversion dependencies and exclusion counts. Load `data/processed/dergipark_tr` or `data/processed/dergipark_en` with the same split name. Pair by article ID. Both views contain the same 93,205 articles.

See the [research log](docs/research_log.md) and [matched Colab prompt study](experiments/prompt/README.md) for the six-split findings and development protocol.

See the [six-dataset Colab runbook](docs/colab_protocol.md) for the paired prompt comparison, development sweep and independent evaluation.
