import tempfile
import unittest
import zipfile
from pathlib import Path

from htc.adapters.interpress_audit import audit


class AuditTest(unittest.TestCase):
    def test_overlap_missing_and_malformed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.zip"
            with zipfile.ZipFile(path, "w") as archive:
                for split in ("train", "test"):
                    archive.writestr(f"interpress_news_category_tr_270k_{split}.tsv",
                                     "ID\tCategoryCode\tCategory\tContent\n"
                                     "1\t1\tSpor\tÖrnek\n2\t1\tSpor\t \n3\t4\n")
            stats = audit(path)
            self.assertEqual(stats["train"]["shared_text"], 0)
            self.assertEqual(stats["test"]["shared_text"], 1)
            self.assertEqual(stats["test"]["empty_text"], 1)
            self.assertEqual(stats["test"]["malformed"], 1)
