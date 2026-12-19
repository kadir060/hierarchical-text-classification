# Interpress v1.0 — dataset and report notes

## Scope and attribution

The source is the [Interpress archive](https://www.interpress.com/downloads/interpress_news_category_tr_270k.zip). Keep the news archive, article-level logs and converted files out of Git. Redistribution rights for the news are unconfirmed.

Level 1 uses [IPTC Media Topics](https://cv.iptc.org/newscodes/mediatopic/), © IPTC, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Turkish translations and the crosswalk are project decisions. This is not an official crosswalk. The proposal cites 30 September 2026. We used the public topic codes and did not verify a historical snapshot or obtain the original team's split IDs. The source of truth is htc/adapters/interpress.py.

| IPTC code | Turkish parent | Interpress leaves (source IDs) |
| --- | --- | --- |
| 01000000 | Sanat, Kültür, Eğlence ve Medya | Kültür Sanat (6), Magazin (7) |
| 04000000 | Ekonomi, İş Dünyası ve Finans | Ekonomi (3), Ticaret (14), İletişim (5) |
| 05000000 | Eğitim | Eğitim (2) |
| 07000000 | Sağlık | Sağlık (8) |
| 08000000 | İnsani İlgi Haberleri | Aktüel (0) |
| 10000000 | Yaşam Tarzı ve Boş Zaman | Yaşam (16), Gıda (4), Seyahat (10), Turizm (15) |
| 11000000 | Siyaset | Siyasi (11), Savunma (9) |
| 13000000 | Bilim ve Teknoloji | Bilişim (1), Teknoloji (13) |
| 15000000 | Spor | Spor (12) |

Use numeric IDs in paths. Leaf zero is valid. For parents the integer drops the leading zero, but taxonomy.json retains the full URI. Eğitim, Sağlık and Spor have identical names at both levels. Resolve by level and ID to avoid ambiguous matching.

İletişim was grouped with business after reviewing corporate communication and recruitment examples. Aktüel is a broad approximation of human interest. Savunma was grouped with politics via national security. Flag these decisions for error analysis. Four parents have only one child. Report leaf accuracy for multi-child parents separately, using the gold parent for eligibility.

## Methods paragraph for the final report

We mapped the 17 original Interpress labels to nine IPTC-based parent topics, keeping one two-level path per article. We compared article bodies after stripping leading and trailing whitespace, preserving internal whitespace, punctuation and case. We removed 753 redundant rows with matching labels and excluded both records of one ambiguous training article assigned to Seyahat and Turizm. This reduced the corpus from 273,601 to 272,846 articles. We retained training examples in preference to matching test copies and kept the earliest source record for other same-label duplicates. After removing 513 training and 242 test records, we reserved 21,836 training articles for development using deterministic proportional stratification by leaf label. The resulting training and test sets contain 196,531 and 54,479 articles. The counts agree with the progress report. Identical membership cannot be inferred from counts alone.

## Reproducibility and limitations

- Source IDs become interpress:<ID>. Deduplication keys are SHA-256 hashes of stripped UTF-8 Content. Titles do not determine identity. Near duplicates, OCR errors and broader label noise remain. The original ZIP is unchanged.
- The 242 test removals include 229 rows matching train and 13 later copies within test under train-first processing. Earlier audit figures counted 214 distinct shared texts and 28 redundant test rows before cross-split removal. They use a different accounting order.
- Development size is floor(0.10 × 218,367). Allocate floor quotas per class then distribute remaining seats by descending fractional remainder with ascending label ID as tie breaker. Shuffle with Python random.Random(42). Source test order is retained. A fresh seed 42 draws pilot_100 from test and smoke_10 contains its first ten IDs. These overlapping views are for evaluation only. Tune on development.
- The earlier E5 analysis used 500 articles per source class from the original training pool before the development split. It was exploratory and did not assign document labels. The development partition is not an untouched external holdout.
- See metadata.json for source hash and sizes, distribution.json for per-split label counts, duplicates.json for removed IDs and reasons, and splits/ for ordered IDs. The conflict group has no retained row.

## Release validation

All 18 tests passed with all four real dataset checks enabled on the local build. The Interpress release test checked 272,846 distinct stripped bodies, all 17 leaf labels in each primary split, expected path assignments and counts, and removal logs. Pilot and smoke samples are nested in the test set. These checks validate data integrity, not classification accuracy or semantic label quality.

```bash
INTERPRESS_DATA=data/processed/interpress HIEPS_DATA=../HiEPS/data WOS_SOURCE=../HiEPS/data/wos python -m unittest discover -s tests -v
```

See [the E5 experiment](../experiments/interpress_e5/README.md) for the 8,500-document exploratory analysis. The 256- and 512-token centered cosine rankings had Spearman correlation 0.994. All 15 non-root internal branches matched between lengths. Only five branches were shared between raw and centered cosine trees at 512 tokens. Clustering informed review but did not replace the IPTC-based mapping.
