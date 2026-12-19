"""Convert the original Interpress archive to the shared two-level schema."""
import argparse
import csv
import hashlib
import io
import json
import random
import zipfile
from collections import Counter
from tempfile import TemporaryFile
from pathlib import Path
from tempfile import TemporaryDirectory

from htc.datasets import load_dataset, require

SOURCE = "https://www.interpress.com/downloads/interpress_news_category_tr_270k.zip"
SHA256 = "f41659ed1f38e36759e382eaef2b6bd3680b3a8d49f4d6ef1829d8d0d999e246"
SEED = 42
# Project translations and mapping. IPTC Media Topics, CC BY 4.0.
IPTC = {
    "01000000": ("Sanat, Kültür, Eğlence ve Medya", [6, 7]),
    "04000000": ("Ekonomi, İş Dünyası ve Finans", [3, 14, 5]),
    "05000000": ("Eğitim", [2]),
    "07000000": ("Sağlık", [8]),
    "08000000": ("İnsani İlgi Haberleri", [0]),
    "10000000": ("Yaşam Tarzı ve Boş Zaman", [16, 4, 10, 15]),
    "11000000": ("Siyaset", [11, 9]),
    "13000000": ("Bilim ve Teknoloji", [1, 13]),
    "15000000": ("Spor", [12]),
}
SLUGS = ("aktuel bilisim egitim ekonomi gida iletisim kultursanat magazin saglik "
         "savunma seyahat siyasi spor teknoloji ticaret turizm yasam").split()
NAMES = ["Aktüel", "Bilişim", "Eğitim", "Ekonomi", "Gıda", "İletişim", "Kültür Sanat",
         "Magazin", "Sağlık", "Savunma", "Seyahat", "Siyasi", "Spor", "Teknoloji",
         "Ticaret", "Turizm", "Yaşam"]
PARENT = {leaf: int(code) for code, (_, leaves) in IPTC.items() for leaf in leaves}


def taxonomy():
    require(sorted(i for _, leaves in IPTC.values() for i in leaves) == list(range(17)),
            "Every original label must have exactly one parent")
    roots = [dict(id=int(code), name=name, parents=[], children=leaves,
                  uri=f"http://cv.iptc.org/newscodes/mediatopic/{code}")
             for code, (name, leaves) in IPTC.items()]
    leaves = [dict(id=i, name=name, parents=[PARENT[i]], source_label=SLUGS[i])
              for i, name in enumerate(NAMES)]
    return dict(dataset="interpress", version="1.0", nodes=roots + leaves,
                attribution="IPTC Media Topics (CC BY 4.0), Turkish names and mapping by project")


def records(archive, split):
    csv.field_size_limit(16_000_000)
    with archive.open(f"interpress_news_category_tr_270k_{split}.tsv") as binary:
        rows = csv.DictReader(io.TextIOWrapper(binary, encoding="utf-8-sig", newline=""),
                              delimiter="\t", quoting=csv.QUOTE_NONE)
        for row in rows:
            require(None not in row and None not in row.values(), f"Malformed {split}:{rows.line_num}")
            leaf = int(row["CategoryCode"])
            require(leaf in PARENT and row["Category"] == SLUGS[leaf], f"Label mismatch {row['ID']}")
            text = row["Content"].strip()
            require(row["ID"].strip() and text, f"Missing ID or text {split}:{rows.line_num}")
            yield dict(id="interpress:" + row["ID"], language="tr", title=row["Title"].strip(),
                       text=text, paths=[[PARENT[leaf], leaf]],
                       metadata=dict(source_split=split, published_at=row["PublishDateTime"],
                                     source_label=row["Category"]))


def first_copies(archive, log):
    seen, ids = {}, set()
    for split in ("train", "test"):
        for doc in records(archive, split):
            key, leaf = doc["id"], doc["paths"][0][1]
            require(key not in ids, f"Repeated source ID {key}")
            ids.add(key)
            digest = hashlib.sha256(doc["text"].encode()).digest()
            if digest in seen:
                old, origin, label = seen[digest]
                log.append(dict(removed=key, kept=old, split=split, kept_split=origin,
                                removed_label=leaf, kept_label=label))
                continue
            seen[digest] = key, split, leaf
            yield doc


def unique_docs(archive, log, spool):
    """Stage first copies on disk so later conflicting labels can invalidate a group."""
    for doc in first_copies(archive, log):
        print(json.dumps(doc, ensure_ascii=False), file=spool)
    conflicts = {r["kept"] for r in log if r["removed_label"] != r["kept_label"]}
    for r in log:
        r["reason"] = "label_conflict" if r["kept"] in conflicts else "duplicate"
        r["group_id"] = r["kept"]
        if r["reason"] == "label_conflict":
            r["kept"] = None
    spool.seek(0)
    for line in spool:
        doc = json.loads(line)
        if doc["id"] in conflicts:
            log.append(dict(removed=doc["id"], kept=None, group_id=doc["id"], reason="label_conflict",
                            split=doc["metadata"]["source_split"], removed_label=doc["paths"][0][1]))
        else:
            yield doc


def partitions(groups, test):
    # Largest remainder allocation with integer arithmetic and stable tie breaking.
    n = sum(map(len, groups.values()))
    target = n // 10
    quotas = {k: len(v)//10 for k, v in groups.items()}
    for k in sorted(groups, key=lambda k: (-(len(groups[k]) % 10), k))[:target-sum(quotas.values())]:
        quotas[k] += 1
    rng = random.Random(SEED)
    train, dev = [], []
    for k in sorted(groups):
        keys = groups[k].copy()
        rng.shuffle(keys)
        dev.extend(keys[:quotas[k]])
        train.extend(keys[quotas[k]:])
    rng.shuffle(train)
    rng.shuffle(dev)
    pilot = random.Random(SEED).sample(test, 100)
    return dict(train=train, development=dev, test=test, pilot_100=pilot, smoke_10=pilot[:10])


def save(path, item):
    path.write_text(json.dumps(item, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")


def convert(source, output):
    if output.exists():
        raise FileExistsError(f"Choose a new destination: {output}")
    with source.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == SHA256, "Unexpected archive version")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "build"
        (root/"splits").mkdir(parents=True)
        save(root/"taxonomy.json", taxonomy())
        groups = {i: [] for i in PARENT}
        test, log = [], []
        with (zipfile.ZipFile(source) as archive,
              TemporaryFile(mode="w+", encoding="utf-8", dir=tmp) as spool,
              (root/"documents.jsonl").open("w", encoding="utf-8") as f):
            for doc in unique_docs(archive, log, spool):
                target = test if doc["metadata"]["source_split"] == "test" else groups[doc["paths"][0][1]]
                target.append(doc["id"])
                print(json.dumps(doc, ensure_ascii=False), file=f)
        save(root/"duplicates.json", log)
        splits = partitions(groups, test)
        for name, keys in splits.items():
            save(root/"splits"/f"{name}.json", dict(name=name, document_ids=keys, seed=SEED,
                 source_split="train" if name in ("train","development") else "test"))
        meta = dict(name="interpress", version="1.0", schema_version=1, taxonomy_version="1.0",
                    language="tr", domain="news", document_type="article", source=SOURCE,
                    source_sha256=SHA256, classification_type="single_path", hierarchy_type="tree",
                    max_depth=2, num_labels=26, labels_per_level=[9,17],
                    num_documents=sum(map(len, groups.values())) + len(test),
                    split_sizes={k:len(v) for k,v in splits.items()},
                    removed_by_split=dict(Counter(r["split"] for r in log)),
                    conflict_rows=sum(r["reason"] == "label_conflict" for r in log))
        save(root/"metadata.json", meta)
        dataset = load_dataset(root)
        require(len(dataset.documents) == meta["num_documents"], "Count mismatch")
        stats = {}
        for name in splits:
            counts = Counter(d.paths[0][-1] for d in dataset.select(name))
            stats[name] = {NAMES[i]: counts[i] for i in range(17)}
        save(root/"distribution.json", stats)
        root.rename(output)
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/processed/interpress"))
    args = parser.parse_args()
    print(convert(args.source, args.output))
