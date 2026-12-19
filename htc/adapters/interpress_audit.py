"""Inspect the original Interpress TSVs before choosing a news taxonomy."""
import argparse
import csv
import hashlib
import io
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path


def audit(path):
    csv.field_size_limit(16_000_000)
    report = {}
    seen_ids, seen_text = set(), set()
    with zipfile.ZipFile(path) as archive:
        for split in ("train", "test"):
            counts, ids, texts = Counter(), set(), set()
            missing = malformed = 0
            filename = f"interpress_news_category_tr_270k_{split}.tsv"
            with archive.open(filename) as binary:
                rows = csv.DictReader(io.TextIOWrapper(binary, encoding="utf-8-sig", newline=""),
                                      delimiter="\t", quoting=csv.QUOTE_NONE)
                for row in rows:
                    if None in row or None in row.values():
                        malformed += 1
                        continue
                    counts[row["CategoryCode"] + "-" + row["Category"]] += 1
                    ids.add(row["ID"])
                    text = row["Content"].strip()
                    if text:
                        texts.add(hashlib.sha256(text.encode()).digest())
                    else:
                        missing += 1
            report[split] = dict(rows=sum(counts.values()) + malformed, malformed=malformed,
                                 empty_text=missing, distinct_ids=len(ids), distinct_text=len(texts),
                                 shared_ids=len(ids & seen_ids), shared_text=len(texts & seen_text),
                                 categories=dict(counts.most_common()))
            seen_ids.update(ids)
            seen_text.update(texts)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(json.dumps(audit(parser.parse_args().archive), ensure_ascii=False, indent=2))
