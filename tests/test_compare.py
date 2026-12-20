import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from htc.datasets import Input
from htc.methods.hieps import HiEPS
from htc.taxonomy import Node, TaxonomyManager
from experiments.prompt.compare import compare_document, decode


class Fake:
    def __init__(self):
        self.generated = []

    def encode(self,args):
        return SimpleNamespace(shape=(1,10))

    def generate(self,ids,codes,multi,version,seed):
        self.generated.append((multi,version,seed))
        raw = json.dumps([codes[-1] if version=='V3' else codes[0]])
        return dict(raw=raw,seconds=1,input_tokens=10,output_tokens=3,limit=0)


class CompareTests(unittest.TestCase):
    def test_policy_and_resume(self):
        tree = TaxonomyManager({k:Node(k,str(k),p) for k,p in enumerate([(),(),(0,),(1,)])})
        classifier = HiEPS(tree,'wos_codes')
        gpu = Fake()
        with tempfile.TemporaryDirectory() as tmp:
            args = classifier,Input('doc','text','en'),Path(tmp),gpu
            pair,unique = compare_document(*args,'Hybrid')
            self.assertEqual(len(gpu.generated),14)
            self.assertEqual(sum(not m for m,v,s in gpu.generated),6)
            self.assertTrue(all(v=='V4' for m,v,s in gpu.generated if not m))
            self.assertEqual(unique['calls'],14)
            for arm in pair:
                self.assertEqual(pair[arm]['cost']['calls'],10)
            self.assertNotEqual(pair['V4']['strategies']['parent_all']['output']['paths'],
                                pair['Hybrid']['strategies']['parent_all']['output']['paths'])
            self.assertEqual(compare_document(*args,'V4'),(pair,unique))
            self.assertEqual(len(gpu.generated),14)

    def test_parser(self):
        self.assertEqual(decode('["NONE"]',['P1'],True),([],True,True))
        self.assertEqual(decode('abc P1 P999',['P1'],True),(['P1'],False,False))
        self.assertEqual(decode('["P1","P1"]',['P1'],True),(['P1'],False,False))
