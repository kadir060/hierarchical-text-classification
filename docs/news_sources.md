# TRT Haber, Anadolu Ajansı and the RCV1 topic tree

These inputs complete the [pending news sources](datasets.md#rcv1-v2-and-trt-haber). No existing dataset, mapping or split changes. Article texts are copyrighted: keep every file under `data/` local.

| Source | Content | Status |
| --- | --- | --- |
| TRT Haber | 24,514 Turkish articles, 9 April to 7 December 2026 plus 825 older ones | Unlabeled. Needs a reviewed taxonomy and paths |
| Anadolu Ajansı | 680 Turkish and 699 English articles, about one week of news | Unlabeled pilot. Too small for training |
| RCV1-v2 | Published hierarchy and topic names | Tree verified. Texts still need the NIST agreement |

## News pools

Ask a teammate for `crawl.jsonl` or collect new pages. Run from the repository root.

```bash
python -m pip install trafilatura
python -m htc.adapters.news_crawl trt_haber --until 09:00
python -m htc.adapters.news_pool trt_haber
```

Use `aa` instead of `trt_haber` for Anadolu Ajansı. Its sitemap lists only the last days. The crawler continues an existing file, checks robots.txt and sends at most one request per second. The second command writes `unlabeled.jsonl` with id, title, text, language and metadata (URL, date, site section and keywords).

Cleaning of the crawl of 7 December 2026:

| Source | Crawled | HTTP error | Not an article | No date | Site menu | Under 20 words | Duplicate text | Kept |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TRT Haber | 24,674 | 5 | 13 | 0 | 5 | 100 | 37 | 24,514 |
| Anadolu Ajansı | 1,400 | 1 | 0 | 15 | 1 | 4 | 0 | 1,379 |

In 4,337 TRT pages (18%) the extracted text also held the site menu, the section name and the next headline. The cleaner removes them, since the section would leak a label. Near duplicates remain.

TRT rows are split by time into 80% train, 10% development and 10% test, so the test set holds the newest articles. This is a proposal and can change until labels exist.

## Label TRT Haber

1. Put the reviewed tree in `data/raw/trt_haber/taxonomy.json`. The importer requires paths of exactly three levels.
2. Add `paths` to each labeled row and save the rows as `data/raw/trt_haber/articles.jsonl`.
3. Run `python -m htc.adapters.news trt_haber`.

Site sections are not usable as labels: Dünya, Gündem and Türkiye cover about 78% of the articles and describe places or general news. Use sections and keywords as hints only.

## RCV1 topics

Download `rcv1.topics.hier.orig` from the [online appendices of Lewis et al.](http://www.ai.mit.edu/projects/jmlr/papers/volume5/lewis04a/) to `data/raw/rcv1/`, then:

```bash
python -m htc.adapters.rcv1_topics
```

All 103 parents that `htc.adapters.news` derives from code prefixes match the published hierarchy. The command writes `topic_names.json`, which maps each code to its description. `rcv1_topics.split(item_id)` gives the LYRL2004 partition for the `split` field.
