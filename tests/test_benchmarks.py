"""Run with HIEPS_DATA pointing at the original repository's data folder."""
import os
import tempfile
import unittest
from pathlib import Path

from htc.adapters import amazon, dbpedia


@unittest.skipUnless(os.getenv("HIEPS_DATA"), "Set HIEPS_DATA to HiEPS/data")
class BenchmarkTests(unittest.TestCase):
    def check_source(self, adapter, name, layers, shared, unique):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / name
            data = adapter.convert(Path(os.environ["HIEPS_DATA"]) / name, out)
            self.assertEqual(len(data.documents), 5000)
            self.assertEqual(len({d.features.text for d in data.documents.values()}), unique)
            self.assertEqual(data.metadata["labels_per_level"], layers)
            self.assertEqual(len(data.splits["pilot_100"]), 100)
            self.assertEqual(data.splits["smoke_10"], data.splits["pilot_100"][:10])
            self.assertEqual(sum(len(n.parents) > 1 for n in data.nodes.values()), shared)
            self.assertEqual(data.metadata["hierarchy_type"], "dag" if shared else "tree")
            for i, row in enumerate(data.select("test")):
                self.assertEqual(row.features.id, f"{name}:eval5k:{i}")
                self.assertEqual(len(row.paths), 1)
                self.assertEqual(len(row.paths[0]), 3)
                self.assertIn(row.paths[0], data.taxonomy.get_paths(row.paths[0][-1]))

    def test_dbpedia(self):
        self.check_source(dbpedia, "dbpedia", [9, 70, 219], 0, 5000)

    def test_amazon(self):
        self.check_source(amazon, "amazon", [6, 64, 472], 24, 4945)
