import os
import tempfile
import unittest
from pathlib import Path

from htc.adapters.wos import convert


class WosTest(unittest.TestCase):
    def test_reject_unverified_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "WOS_id2info.pkl").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Source mismatch"):
                convert(root, root / "output")
            self.assertFalse((root / "output").exists())

    @unittest.skipUnless(os.getenv("WOS_SOURCE"), "Set WOS_SOURCE to HiEPS/data/wos")
    def test_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = convert(Path(os.environ["WOS_SOURCE"]), Path(tmp) / "converted")
            self.assertEqual(len(data.documents), 4698)
            self.assertEqual(len(data.nodes), 141)
            self.assertEqual(len(data.splits["pilot_100"]), 100)
            self.assertEqual(data.splits["smoke_10"], data.splits["pilot_100"][:10])
            first = next(data.select("pilot_100"))
            self.assertEqual(first.features.id, "wos:eval5k:912")
            self.assertEqual([data.nodes[i].name for i in first.paths[0]],
                             ["civil engineering", "construction management"])
            for leaf in data.taxonomy.get_leaves():
                self.assertEqual(len(list(data.taxonomy.get_paths(leaf))), 1)
