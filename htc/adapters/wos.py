"""Convert the pinned HiEPS WOS evaluation release without importing HiEPS."""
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
CHECKSUMS = {
    "WOS_id2info.pkl": "8ff629f42f1435079659b13d3ae7178ef1f89c35399d9a78476476613a85328b",
    "WOS_id2label.pkl": "d6e908aacb81d10559cdf4e6db35f949b0a5c58ae67bcef1fdc4e10ca94d6c9f",
    "WOS_id2path.pkl": "35e42d3d7cc6205e4660bb4d7a3ff3b6ea67a457924d2239a0fdaffbdf56b681",
    "WOS_layer2ids.pkl": "704fa0c224d2ab91779c9f15a9c6f3337869049b0c612f73c6ddc955a79dedf5",
    "eval5k.csv": "55006cd45fe1a83098aa4745da1292501738a3a8f4b5c212ec25dadb3b1aa85e",
}


def source_data(source):
    """Only deserialize exact known release bytes. Row IDs depend on CSV order."""
    result = {}
    for name, digest in CHECKSUMS.items():
        raw = (source / name).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == digest, f"Source mismatch: {name}")
        if name.endswith(".pkl"):
            result[name[4:-4]] = pickle.loads(raw)
        else:
            result["rows"] = list(csv.reader(io.StringIO(raw.decode("utf-8"), newline="")))
    return result


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def convert(source: Path, output: Path):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    data = source_data(source)
    rows, layers = data["rows"], data["layer2ids"]
    names, info = data["id2label"], data["id2info"]
    labels = {name: key for key, name in names.items()}
    require(len(rows) == 4698 and list(map(len, layers)) == [7, 134], "Unexpected WOS size")
    nodes = [dict(id=i, name=names[i], parents=info[i]["parent"], children=info[i]["children"])
             for layer in layers for i in layer]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "wos"
        (root / "splits").mkdir(parents=True)
        save(root / "taxonomy.json", dict(dataset="wos", version="1.0", nodes=nodes))
        save(root / "metadata.json", dict(
            name="wos", schema_version=1, version="1.0", taxonomy_version="1.0",
            source=f"https://github.com/MingxuanXia/HiEPS/tree/{REVISION}/data/wos",
            source_sha256=CHECKSUMS, language="en", domain="academic",
            document_type="abstract", classification_type="single_path",
            hierarchy_type="tree", num_documents=len(rows), num_labels=len(nodes),
            max_depth=len(layers), labels_per_level=list(map(len, layers))))
        keys = []
        with (root / "documents.jsonl").open("w", encoding="utf-8") as stream:
            for i, (upper, lower, text) in enumerate(rows):
                require(data["id2path"][labels[lower]] == [upper, lower], f"Bad source row {i}")
                key = f"wos:eval5k:{i}"
                keys.append(key)
                doc = dict(id=key, language="en", text=text, paths=[[labels[upper], labels[lower]]],
                           metadata={"source_row": i})
                print(json.dumps(doc, ensure_ascii=False), file=stream)
        pilot = random.Random(42).sample(keys, 100)
        for name, subset in (("test", keys), ("pilot_100", pilot), ("smoke_10", pilot[:10])):
            manifest = dict(name=name, document_ids=subset)
            if name != "test":
                manifest.update(seed=42, source_split="test")
            save(root / "splits" / f"{name}.json", manifest)

        dataset = load_dataset(root)
        for i, row in enumerate(dataset.select("test")):
            a, b, text = rows[i]
            require(row.features.id == keys[i] and row.features.text == text
                    and row.paths == ((labels[a], labels[b]),), f"Round-trip error at {i}")
        for level, ids in enumerate(layers, 1):
            require(dataset.taxonomy.get_labels_by_level(level) == tuple(ids), "Level order")
        for i in names:
            require(dataset.taxonomy.get_children(i) == tuple(info[i]["children"]), "Child order")
        root.rename(output)
    return dataset


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="HiEPS/data/wos directory")
    parser.add_argument("--output", type=Path, default=Path("data/processed/wos"))
    args = parser.parse_args()
    result = convert(args.source, args.output)
    print(args.output, {key: len(val) for key, val in result.splits.items()})
