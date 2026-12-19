"""Convert the pinned HiEPS evaluation release without importing HiEPS."""
import argparse
import csv
import hashlib
import io
import json
import pickle
import random
from pathlib import Path
from tempfile import TemporaryDirectory

from htc.datasets import load_dataset, require

REVISION = "41bf4bd4b39f23a8b28fb56323c1b68bf8926c06"
def source_data(source, checksums):
    """Only deserialize exact known release bytes. Row IDs depend on CSV order."""
    result = {}
    for name, digest in checksums.items():
        raw = (source / name).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == digest, f"Source mismatch: {name}")
        if name.endswith(".pkl"):
            result[name.split("_", 1)[1][:-4]] = pickle.loads(raw)
        else:
            result["rows"] = list(csv.reader(io.StringIO(raw.decode("utf-8"), newline="")))
    return result


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def convert(source: Path, output: Path, name, checksums, size, domain, kind):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    data = source_data(source, checksums)
    rows, layers = data["rows"], data["layer2ids"]
    names, info = data["id2label"], data["id2info"]
    labels = {name: key for key, name in names.items()}
    require((len(rows), list(map(len, layers))) == size, f"Unexpected {name} size")
    nodes = [dict(id=i, name=names[i], parents=info[i]["parent"], children=info[i]["children"])
             for layer in layers for i in layer]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / name
        (root / "splits").mkdir(parents=True)
        save(root / "taxonomy.json", dict(dataset=name, version="1.0", nodes=nodes))
        save(root / "metadata.json", dict(
            name=name, schema_version=1, version="1.0", taxonomy_version="1.0",
            source=f"https://github.com/MingxuanXia/HiEPS/tree/{REVISION}/data/{name}",
            source_sha256=checksums, language="en", domain=domain,
            document_type=kind, classification_type="single_path",
            hierarchy_type="dag" if any(len(n["parents"]) > 1 for n in nodes) else "tree",
            num_documents=len(rows), num_labels=len(nodes),
            max_depth=len(layers), labels_per_level=list(map(len, layers))))
        keys = []
        with (root / "documents.jsonl").open("w", encoding="utf-8") as stream:
            for i, (*categories, text) in enumerate(rows):
                path = [labels[c] for c in categories]
                if name == "amazon":
                    display = ", ".join(c.split("-", 1)[1] for c in categories)
                    valid = display in data["id2paths"][path[-1]]
                else:
                    valid = data["id2path"][path[-1]] == categories
                require(len(path) == len(layers) and valid, f"Bad source row {i}")
                key = f"{name}:eval5k:{i}"
                keys.append(key)
                doc = dict(id=key, language="en", text=text, paths=[path],
                           metadata={"source_row": i})
                print(json.dumps(doc, ensure_ascii=False), file=stream)
        pilot = random.Random(42).sample(keys, 100)
        for split, subset in (("test", keys), ("pilot_100", pilot), ("smoke_10", pilot[:10])):
            manifest = dict(name=split, document_ids=subset)
            if split != "test":
                manifest.update(seed=42, source_split="test")
            save(root / "splits" / f"{split}.json", manifest)

        dataset = load_dataset(root)
        for i, row in enumerate(dataset.select("test")):
            *categories, text = rows[i]
            require(row.features.id == keys[i] and row.features.text == text
                    and row.paths == (tuple(labels[c] for c in categories),), f"Round-trip error at {i}")
        for level, ids in enumerate(layers, 1):
            require(dataset.taxonomy.get_labels_by_level(level) == tuple(ids), "Level order")
        for i in names:
            require(dataset.taxonomy.get_children(i) == tuple(info[i]["children"]), "Child order")
        root.rename(output)
    return dataset


def cli(name, convert_dataset):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help=f"HiEPS/data/{name} directory")
    parser.add_argument("--output", type=Path, default=Path("data/processed") / name)
    args = parser.parse_args()
    result = convert_dataset(args.source, args.output)
    print(args.output, {key: len(val) for key, val in result.splits.items()})
