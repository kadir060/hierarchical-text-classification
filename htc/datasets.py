"""Read and validate version 1 datasets using only the standard library."""
import json
from dataclasses import dataclass
from pathlib import Path

LabelPath = tuple[int, ...]


@dataclass(frozen=True)
class Input:
    id: str
    text: str
    language: str
    title: str | None = None


@dataclass(frozen=True)
class Document:
    features: Input
    paths: tuple[LabelPath, ...]
    metadata: dict


@dataclass(frozen=True)
class Node:
    id: int
    name: str
    parents: tuple[int, ...]


@dataclass
class Dataset:
    nodes: dict[int, Node]
    documents: dict[str, Document]
    splits: dict[str, list[str]]
    metadata: dict

    def select(self, split: str):
        """Yield documents in manifest order, including non-contiguous source IDs."""
        for key in self.splits[split]:
            yield self.documents[key]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def text(value):
    return isinstance(value, str) and bool(value.strip())


def ids(values):
    return isinstance(values, list) and all(type(i) is int and i >= 0 for i in values)


def read(file):
    obj = json.loads(file.read_text(encoding="utf-8"))
    require(isinstance(obj, dict), f"{file}: expected JSON object")
    return obj


def load_dataset(directory: str | Path) -> Dataset:
    root = Path(directory)
    meta = read(root / "metadata.json")
    tax = read(root / "taxonomy.json")
    require(meta.get("schema_version") == 1 and text(meta.get("name"))
            and text(meta.get("version")), "Invalid dataset metadata")
    require(tax.get("dataset") == meta["name"] and text(tax.get("version"))
            and tax["version"] == meta.get("taxonomy_version"), "Taxonomy mismatch")
    nodes = {}
    require(isinstance(tax.get("nodes"), list) and tax["nodes"], "Missing nodes")
    for item in tax["nodes"]:
        require(isinstance(item, dict), "Invalid node")
        key, parents = item.get("id"), item.get("parents")
        require(ids([key]) and key not in nodes and text(item.get("name"))
                and ids(parents) and len(set(parents)) == len(parents),
                f"Invalid or duplicate node {key}")
        nodes[key] = Node(key, item["name"], tuple(parents))

    # Visit every component, even branches absent from the selected sample.
    done, visiting = set(), set()

    def visit(key):
        if key in done:
            return
        require(key in nodes, f"Unknown parent {key}")
        require(key not in visiting, f"Cycle at node {key}")
        visiting.add(key)
        for parent in nodes[key].parents:
            visit(parent)
        visiting.remove(key)
        done.add(key)

    for key in nodes:
        visit(key)

    documents = {}
    with (root / "documents.jsonl").open(encoding="utf-8") as stream:
        for line, raw in enumerate(stream, 1):
            where = f"documents.jsonl:{line}"
            try:
                row = json.loads(raw)
            except ValueError as error:
                raise ValueError(f"{where}: {error}") from error
            require(isinstance(row, dict), where)
            key, paths = row.get("id"), row.get("paths")
            require(text(key) and key not in documents, f"{where}: invalid or duplicate ID")
            require(text(row.get("text")) and text(row.get("language"))
                    and isinstance(row.get("title"), (str, type(None)))
                    and isinstance(row.get("metadata", {}), dict), f"{where}: invalid fields")
            require(isinstance(paths, list) and paths, f"{where}: missing paths")
            for path in paths:
                require(ids(path) and path and all(i in nodes for i in path)
                        and not nodes[path[0]].parents
                        and all(a in nodes[b].parents for a, b in zip(path, path[1:])),
                        f"{where}: invalid path {path}")
            labels = tuple(map(tuple, paths))
            require(len(set(labels)) == len(labels), f"{where}: duplicate path")
            features = Input(key, row["text"], row["language"], row.get("title"))
            documents[key] = Document(features, labels, row.get("metadata", {}))
    require(documents, "No documents")

    splits = {}
    assigned = set()
    for file in sorted((root / "splits").glob("*.json")):
        manifest = read(file)
        keys = manifest.get("document_ids")
        require(manifest.get("name") == file.stem and isinstance(keys, list) and keys
                and all(text(k) and k in documents for k in keys)
                and len(set(keys)) == len(keys), f"{file}: invalid split")
        if file.stem in {"train", "validation", "development", "test"}:
            require(assigned.isdisjoint(keys), f"{file}: overlapping partitions")
            assigned.update(keys)
        splits[file.stem] = keys
    require(splits, "No split manifests")
    return Dataset(nodes, documents, splits, meta)
