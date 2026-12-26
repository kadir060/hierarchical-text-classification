# Dataset contract v1

Each source has its own directory and taxonomy. Reuse a taxonomy across sources only after verifying category meanings and IDs. ID 2 in two unrelated datasets can mean different things.

| File | Required content |
| --- | --- |
| [metadata.json](../examples/toy/metadata.json) | Integer schema_version 1, name, version and taxonomy_version as strings for the latter three fields |
| [taxonomy.json](../examples/toy/taxonomy.json) | dataset matching name, version matching taxonomy_version, and a nonempty nodes array |
| [documents.jsonl](../examples/toy/documents.jsonl) | One UTF-8 JSON object per line |
| [splits/](../examples/toy/splits) | At least one named JSON manifest |

## Labels and documents

Each node has a unique nonnegative integer `id`, a display `name` and a list of immediate `parents`. Roots have no parents. All referenced nodes must exist. Cycles are rejected. A node can have several parents, so its depth can depend on the route. Preserve original node order for prompt reproducibility.

A labeled document requires a stable string `id`, nonempty `text`, `language` (prefer an ISO code such as tr or en) and one or more distinct `paths`. Optional fields are `title` and a `metadata` object. Preserve full text. Keep source IDs, timestamps and annotation provenance in metadata.

Each path starts at a root and follows direct edges. An annotation may stop at an internal node. The toy document toy:2 has both [1,3,4] and [0,2]. These are two annotations. Do not expand alternate parent routes automatically. During evaluation compare IDs within the same taxonomy version.

## Split policy

A manifest has `name` matching its file stem and an ordered array of unique `document_ids`. Store sampling seeds for audit and the actual IDs for replay. Train, validation, development and test are mutually exclusive by ID. Sample manifests such as pilot_100 may overlap them. Check content duplicates separately before training. Keep any examples used for tuning out of an independent final evaluation.

## Adapter checklist

1. Record source URL, revision, usage terms and label provenance in metadata. Preserve the raw files separately.
2. Export the taxonomy and labels without renumbering stable source IDs. For string keys, persist a deterministic integer mapping. Version changes to label meanings or edges.
3. Export the documents and ordered split manifests. Validate with `python -m htc data/processed/<dataset>`.
4. Test a known label path and verify source counts. Add a synthetic fixture for any unusual source format.

## Taxonomy Manager

Use `data.taxonomy` after loading. All queries use integer IDs. Roots are level 1. Levels use taxonomy file order. Optional node field `children` specifies sibling order and must exactly match the edges implied by parents. This preserves the HiEPS prompt order independently of flattened label order.

| Query | Meaning |
| --- | --- |
| get_roots(), get_leaves() | Top-level IDs and IDs without children |
| get_children(i), get_parents(i) | Direct links in declared order |
| get_ancestors(i) | All strict ancestors in file order |
| get_paths(i) | Iterator of all root-to-i paths, including alternate parents |
| is_valid_path(path) | Checks a complete route from a root, allowing internal endpoints |
| get_labels_by_level(n), get_max_depth() | All reachable depths count, even for shared nodes |
| to_bfs(), to_dfs() | Breadth-first and preorder depth-first traversals, visiting shared IDs once |

## WOS evaluation release

The adapter reads the original [HiEPS WOS files](https://github.com/MingxuanXia/HiEPS/tree/41bf4bd4b39f23a8b28fb56323c1b68bf8926c06/data/wos). File digests pin the exact CSV order and label dictionaries before deserialization. If the source changes, review the revision and ID mapping before updating checksums. The converter refuses to replace an existing output. Use `--output data/processed/wos_check` for a separate copy.

| Split | Rows | Use |
| --- | ---: | --- |
| test | 4698 | Entire published evaluation CSV in source order |
| pilot_100 | 100 | Colab sample drawn without replacement with Python seed 42 |
| smoke_10 | 10 | First ten pilot rows, different from the original local 7B run |

These are nested views of the same evaluation pool. No training split is provided. Pilot results are exploratory. Keep the full benchmark separate from any claims of independent testing after tuning.

Join Colab records by their internal ID, never their filename prefix. File 000 corresponds to wos:eval5k:912. The integer suffix is the zero-based CSV record index. Text and label IDs are preserved. Read taxonomy names from node.name. The adapter validates every converted record before publishing the directory.

## WOS supervised release

The evaluation release has no training split, so supervised methods need `wos_supervised`. It keeps the taxonomy, test, pilot_100 and smoke_10 above unchanged, with the same document IDs. It adds training and development abstracts from the original [WOS-46985 workbook](https://data.mendeley.com/datasets/9rw3vkcfy4/6) (Kowsari et al. 2017, file Meta-data/Data.xlsx, pinned by SHA-256).

```bash
python -m pip install openpyxl==3.1.5
python -m htc.adapters.wos_supervised ../HiEPS/data/wos data/raw/wos/Data.xlsx
WOS_SOURCE=../HiEPS/data/wos WOS_WORKBOOK=data/raw/wos/Data.xlsx python -m unittest discover -s tests -p test_wos_supervised.py
```

| Split | Rows |
| --- | ---: |
| train | 38,014 |
| development | 4,223 |
| test | 4,698 |

**Do not train on another WOS split and evaluate here.** All 4,698 evaluation abstracts come from the same 46,985 documents. A random 70/15/15 split of the workbook, as in the progress report, puts 3,286 of them (70%) in training. Texts are compared after removing case, spacing and punctuation, because 990 evaluation abstracts differ from the workbook in these. Eighteen of the remaining abstracts still have a TF-IDF cosine above 0.8 with an evaluation abstract. They are kept.

**Labels follow HiEPS, not the workbook.** HiEPS has 134 areas and merges five workbook areas into others: highway network system into geotextile, electrical generator into analog signal processing, satellite radio into electric motor, and, under medicine only, depression into atrial fibrillation and schizophrenia into bipolar disorder. Some of these look like upstream errors. We apply the same merges to the training data so that both methods share one label space. The mapping was inferred from the evaluation labels and reproduces 4,697 of 4,698. The exception is the only test document labeled electrical generator, which therefore has no training examples.

We drop 35 abstracts whose area is outside the HiEPS taxonomy, 13 repeated texts and one text with two different labels. Development is a 10% sample stratified by area (seed 42). The split is not the published HGCLR split, so scores are not comparable with that paper.

## DBpedia and Amazon

The [DBpedia](https://github.com/MingxuanXia/HiEPS/tree/41bf4bd4b39f23a8b28fb56323c1b68bf8926c06/data/dbpedia) and [Amazon](https://github.com/MingxuanXia/HiEPS/tree/41bf4bd4b39f23a8b28fb56323c1b68bf8926c06/data/amazon) adapters read the three labels and text from each original eval5k.csv record. Each exports test (5,000), pilot_100 and smoke_10 following the WOS sampling convention. Each dataset has its own ID namespace and label dictionary.

| Source | Levels | Nodes | Structure | Unique texts |
| --- | --- | --- | --- | --- |
| DBpedia | 9 / 70 / 219 | 298 | Tree | 5,000 |
| Amazon | 6 / 64 / 472 | 542 | DAG | 4,945 |

Amazon has 24 nodes with multiple parents. Each review keeps exactly its annotated path. Alternate paths belong to the taxonomy, not the annotation. Keep numeric level prefixes in node names to distinguish source labels. For prompt display only, remove the first prefix with `node.name.split("-", 1)[1]`. Preserve repeated texts for benchmark replication. Group duplicates before designing any new partitions.

## Interpress source audit

The [dataset repository](https://huggingface.co/datasets/yavuzkomecoglu/interpress_news_category_tr/tree/main) lists an unknown license. Keep the archive outside version control. The upstream loading script references two TSV files inside a ZIP hosted by Interpress. Download the data directly without executing the remote script.

```bash
mkdir -p data/raw/interpress
curl -fL -C - https://www.interpress.com/downloads/interpress_news_category_tr_270k.zip -o data/raw/interpress/interpress.zip
python -m htc.adapters.interpress_audit data/raw/interpress/interpress.zip
```

The audit reads train before test. Shared counts in test measure overlap with train. Text comparison strips surrounding whitespace and excludes blank content. Malformed rows are counted separately. Source categories are candidate leaf labels. The audit preserves source labels. The [Interpress converter](interpress.md) assigns upper-level nodes.

## DergiPark

See [the paired conversion and exclusions](dergipark.md). Scenario E retains 93,205 pairs. Keep both views in the same partition.

## RCV1-v2 and TRT Haber

Run from the repository root. Keep all inputs local. The [NIST Reuters collection](https://trec.nist.gov/data/reuters/reuters.html) requires separate access to article texts. The public topic judgments distributed via scikit-learn contain no prose.

```bash
mkdir -p data/raw/rcv1
curl -fL https://ndownloader.figshare.com/files/5976048 -o data/raw/rcv1/topics.gz
python -m htc.adapters.news rcv1 --audit
```

The audit pins the SHA-256 and checks every ancestor. We reconstructed the 4/55/43/1 hierarchy from code prefixes, without independent verification against the original hierarchy file. Numeric subcodes roll up one digit until two digits remain. Other codes map to the corresponding CAT root by initial. Display names are codes. Removing redundant ancestors leaves 547,655 single-path and 256,759 multi-path articles. No articles have been imported yet.

Supply UTF-8 articles.jsonl under data/raw/rcv1 or data/raw/trt_haber. Each line needs string id, text and split (train, development or test). Optional fields are title and metadata. Use source partitions and unique IDs. For Reuters use decimal item IDs as strings. All 804,414 must match. Do not substitute feature vectors for prose. The full import needs enough RAM for the entire corpus.

TRT requires a reviewed taxonomy.json with nodes as in examples/toy and integer paths per article, for example `{"id":"42","text":"Example","split":"test","paths":[[0,1,2]]}`. We provisionally require three levels. This is a proposed input contract tested with synthetic examples. No verified TRT annotations are bundled.

Run `python -m htc.adapters.news rcv1` or `python -m htc.adapters.news trt_haber`. The importer validates before publishing and refuses existing output. For at least 100 test records it generates pilot_100 and smoke_10.
