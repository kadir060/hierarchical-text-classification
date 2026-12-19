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

### WOS pilot migration plan

Use the original evaluation CSV row number (zero-based) in IDs like `wos:eval5k:912`. Preserve the Colab order from documents.jsonl. The pilot index 000 is not WOS row 0. Map Colab node field `label` to `name`, preserve IDs and parents, normalize the version to a string, then add metadata and split manifests. The current loader expects this conversion. Keep the original 4,698-document evaluation pool separate from training. Never regenerate pilot IDs from a reordered CSV.
