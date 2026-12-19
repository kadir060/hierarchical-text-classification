# DergiPark TR/EN source audit

This pre-conversion audit uses [musapeker/dergipark-tr-en-abstracts](https://huggingface.co/datasets/musapeker/dergipark-tr-en-abstracts/tree/99db31b5de3f6230f1131dc4ff0afdf7b3dc32b7) and the [UKOD 1.1 announcement](https://dergipark.org.tr/tr/pub/subjects). Retain article author/journal attribution, DOI, URL and license on conversion. The dataset card lists CC BY-NC-SA 4.0 and individual row licenses. Raw sources and generated audit files stay out of Git.

Run from the repository root with Python 3.12 and the optional audit packages. Download commands are for a fresh checkout.

```bash
python -m pip install pyarrow==24.0.0 openpyxl==3.1.5 tokenizers==0.23.3
D=data/raw/dergipark
mkdir -p "$D"
base=https://huggingface.co/datasets/musapeker/dergipark-tr-en-abstracts/resolve/99db31b5de3f6230f1131dc4ff0afdf7b3dc32b7
for f in README.md train.parquet dev.parquet test.parquet; do
  curl -fL "$base/$f" -o "$D/$f"
done
curl -fL https://dergipark.org.tr/tr/download/file/124 -o "$D/ukod_1.1.xlsx"
curl -fL https://huggingface.co/FacebookAI/xlm-roberta-base/resolve/main/tokenizer.json -o "$D/tokenizer.json"
python -m htc.adapters.dergipark_audit "$D" results/dergipark
```

## Methods and results for the report

The release contains 166,444 unique OAI IDs from 912 journal codes. Each record has both abstracts. No journal code crosses partitions. We retained the original journal-level splits. We reconstructed the bilingual UKOD tree from workbook order and depth, using Excel row numbers as local IDs rather than official codes. There are 23, 230 and 2,856 nodes at levels 1, 2 and 3.

We pooled Turkish and English area names for each article and matched them against both UKOD name columns after case folding, dotted-i normalization and whitespace normalization. A name only contributes a label when it identifies one node. Of 57,797 excluded articles, 56,987 had no area tags and 810 had tags but no unique match. We kept an article if at least one name resolved. We counted ancestors once per article and removed paths that were strict prefixes of longer assigned paths when counting multiple paths.

| Partition | Original pairs | No tags | Unresolved only | Retained | Progress report |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 138343 | 47209 | 714 | 90420 | 90420 |
| Development | 11118 | 4508 | 37 | 6573 | 6573 |
| Test | 16983 | 5270 | 59 | 11654 | 11654 |

The retained 108,647 articles have median abstract lengths of 164 Turkish and 204 English whitespace-separated words. XLM-RoBERTa-base on the same 20,000 paired IDs (reservoir sample, seed 42, special tokens included) found 6.485% and 5.885% over 512 tokens respectively. Maximum path depths 1/2/3 occurred in 14,466 / 20,192 / 73,989 articles. Mean labels including ancestors was 2.84. These match the report at published precision.

Two differences remain. Active levels contain 23 / 220 / 2299 nodes compared with 23 / 221 / 2305 reported. Of the mapped articles, 14,489 (13.336%) have multiple maximal paths compared with 13.4% reported. Forty normalized keys refer to multiple nodes. For example, both Turkish and English names of Communication Studies occur at workbook rows 560 and 651. Review unresolved.json and the original mapping before finalizing the adapter. Matching totals alone do not establish identical labels or IDs.

The output includes audit.json, ukod.json, unresolved.json and sample_ids.json. The original files remain intact. The audit is separate from conversion.

## Final experiment selection — scenario E only

From the repository root, install the optional packages above and run:

```bash
python -m htc.adapters.dergipark data/raw/dergipark
DERGIPARK_DATA=data/processed python -m unittest discover -s tests -p test_dergipark.py
```

### Methods paragraph for the final report

We restricted DergiPark to a fully resolved single-path subset for paired Turkish and English classification. We pooled all nonempty subject names across languages. Every supplied name had to resolve to exactly one UKOD 1.1 node, and all resolved nodes had to lie on one root-to-category path. Ancestor annotations along that path did not count as separate paths. We preserved shorter paths and the original journal-level split. This retained 93,205 paired articles (77,472 training, 5,797 development, 9,936 test), a 14.21% reduction from the 108,647 partially or fully mapped articles in the progress report. The stricter selection excludes explicitly interdisciplinary multi-path cases and may favor subjects with more consistent metadata. Scores on this subset cannot be directly compared with the full mapped set.

### Sequential exclusions from the mapped pool

| Partition | Mapped | Ambiguous name | Multiple remaining paths | Other unmatched name | Kept |
|---|---:|---:|---:|---:|---:|
| Train | 90,420 | 769 | 11,819 | 360 | 77,472 |
| Development | 6,573 | 53 | 677 | 46 | 5,797 |
| Test | 11,654 | 65 | 1,601 | 52 | 9,936 |
| Total | 108,647 | 887 | 14,097 | 458 | 93,205 |

Each article is counted at its first exclusion. The audit above describes the original pool, not the selected release. Both language directories share IDs, paths, source order, and a seed-42 pilot sample from test. The first ten pilot IDs form smoke_10. Use language-specific cache keys. The active tree has 23 / 216 / 1,943 nodes. Paths end at levels 1, 2 and 3 for 14,348, 19,592 and 59,265 articles respectively. The workbook's English name for row 1305 (Sosyal Hizmetler) is blank after trimming. We use the project translation Social Services for display only, after matching. No additional subjects were inferred. Keep per-article license and attribution metadata when reusing the abstracts.
