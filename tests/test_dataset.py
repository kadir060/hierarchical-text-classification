import json
import shutil
import tempfile
import unittest
from pathlib import Path

from htc.datasets import load_dataset
from htc.methods.example import predict


class DatasetTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "toy"
        shutil.copytree(Path(__file__).resolve().parents[1] / "examples/toy", self.root)

    def test_manifest_order_and_inputs(self):
        data = load_dataset(self.root)
        first, second = data.select("pilot")
        self.assertEqual(first.features.id, "toy:2")
        self.assertEqual(first.paths, ((1, 3, 4), (0, 2)))
        self.assertFalse(hasattr(first.features, "paths"))
        self.assertEqual(predict(second.features, data.nodes), [(0, 2)])

    def test_bad_edge(self):
        file = self.root / "documents.jsonl"
        file.write_text(file.read_text().replace("[0,2]", "[1,2]"))
        with self.assertRaisesRegex(ValueError, "invalid path"):
            load_dataset(self.root)

    def test_cycle(self):
        file = self.root / "taxonomy.json"
        tax = json.loads(file.read_text())
        tax["nodes"][0]["parents"] = [4]
        file.write_text(json.dumps(tax))
        with self.assertRaisesRegex(ValueError, "Cycle"):
            load_dataset(self.root)

    def test_duplicate_documents(self):
        file = self.root / "documents.jsonl"
        file.write_text(file.read_text() * 2)
        with self.assertRaisesRegex(ValueError, "duplicate ID"):
            load_dataset(self.root)

    def test_overlap(self):
        for name in ("train", "test"):
            (self.root / "splits" / f"{name}.json").write_text(
                json.dumps(dict(name=name, document_ids=["toy:1"])))
        with self.assertRaisesRegex(ValueError, "overlapping"):
            load_dataset(self.root)
