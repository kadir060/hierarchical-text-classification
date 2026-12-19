# Interpress category analysis

From the repository root, use the original Interpress archive described in docs/datasets.md. Use an isolated Python 3.12 environment. The first run downloads the pinned multilingual E5 model. No articles are sent to an inference API.

```bash
python -m pip install -r experiments/interpress_e5/requirements.txt
mkdir -p results/interpress_e5/extended
cd results/interpress_e5
S=../../experiments/interpress_e5
python "$S/sample.py" ../../data/raw/interpress/interpress.zip out
cp out/sample.jsonl extended/
python "$S/embed.py" out hub 256
python "$S/embed.py" extended hub 512
python "$S/analyze.py" out
python "$S/analyze.py" extended
python "$S/compare.py"
```

Use extended for the primary 512-token results. The out directory contains the 256-token sensitivity check and ids.csv. Rows of vectors.npy match ids.csv. Keep all sampled data and embeddings local. The comparison uses the same articles for both lengths.

Sampling uses seed 42 and source order. Test content hashes exclude exact overlaps. For identical stripped training texts the first record wins. Draw 500 per original label. Encode title plus the first 6,000 characters of content with the query prefix, attention-masked mean pooling and unit normalization. Average unit vectors per category. Compare raw centroids and centroids minus the equal-weight mean of the 17 centroids. Cluster with average linkage on one minus centered cosine. Category codes 0 through 16 follow the original Interpress release.

In each of 300 stratified bootstrap replicates, resample 500 documents per category with replacement, recompute centering and rebuild the hierarchy. Branch support counts identical sets of descendant labels regardless of their internal order. The p025 and p975 columns are empirical resampling quantiles, not calibrated population confidence intervals. Similar writing styles and publication sources can drive similarity. No taxonomy is assigned by this experiment.
