import hashlib
import io
import json
import os
import unittest
import zipfile
from pathlib import Path

from htc.adapters.interpress import IPTC, PARENT, partitions, taxonomy, unique_docs
from htc.datasets import load_dataset


class InterpressTests(unittest.TestCase):
    def test_mapping(self):
        nodes = taxonomy()["nodes"]
        self.assertEqual(len(set(n["id"] for n in nodes)), 26)
        self.assertEqual(len(IPTC), 9)
        self.assertEqual([PARENT[i] // 1_000_000 for i in range(17)],
                         [8,13,5,4,10,4,1,1,7,11,10,11,15,13,4,10,10])

    def test_conflict_quarantine(self):
        log = []
        with zipfile.ZipFile(io.BytesIO(), "w") as z:
            for s, text in [("train","spor\t1\t12\t a \nspor\t2\t12\ta\n"),
                            ("test","gida\t3\t4\ta\ngida\t4\t4\tb\n")]:
                z.writestr(f"interpress_news_category_tr_270k_{s}.tsv",
                           "Category\tID\tCategoryCode\tContent\tTitle\tPublishDateTime\n"
                           + "".join(line+"\ttitle\tdate\n" for line in text.splitlines()))
            rows = list(unique_docs(z, log, io.StringIO()))
        self.assertEqual([r["id"] for r in rows], ["interpress:4"])
        self.assertEqual([r["kept"] for r in log], [None]*3)
        self.assertEqual(log[1]["removed_label"], 4)

    def test_stratification(self):
        groups = {k: [f"{k}:{i}" for i in range(101)] for k in range(17)}
        a = partitions(groups, list(range(150)))
        self.assertEqual(a, partitions(groups, list(range(150))))
        self.assertEqual(len(a["development"]),171)
        self.assertFalse(set(a["train"]) & set(a["development"]))

    @unittest.skipUnless(os.getenv("INTERPRESS_DATA"), "Set INTERPRESS_DATA to processed folder")
    def test_release(self):
        root = Path(os.environ["INTERPRESS_DATA"])
        data = load_dataset(root)
        self.assertEqual(len(data.documents),272846)
        self.assertEqual(len(data.taxonomy.get_roots()),9)
        self.assertEqual(len(data.taxonomy.get_leaves()),17)
        self.assertEqual(data.taxonomy.get_max_depth(),2)
        self.assertEqual(data.splits["smoke_10"],data.splits["pilot_100"][:10])
        self.assertTrue(set(data.splits["pilot_100"]) <= set(data.splits["test"]))
        self.assertEqual(len(data.splits["pilot_100"]),100)
        seen = set()
        for name,n in [("train",196531),("development",21836),("test",54479)]:
            self.assertEqual(len(data.splits[name]),n)
            labels = set()
            for doc in data.select(name):
                self.assertEqual(doc.metadata["source_split"],"test" if name=="test" else "train")
                self.assertEqual(len(doc.paths),1)
                parent,leaf = doc.paths[0]
                self.assertEqual(parent,PARENT[leaf])
                labels.add(leaf)
                seen.add(hashlib.sha256(doc.features.text.strip().encode()).digest())
            self.assertEqual(labels,set(range(17)))
        self.assertEqual(len(seen),len(data.documents))
        log = json.loads((root/"duplicates.json").read_text())
        self.assertEqual(len(log),755)
        self.assertTrue(all((r["kept"] in data.documents or r["reason"] == "label_conflict") and r["removed"] not in data.documents for r in log))
