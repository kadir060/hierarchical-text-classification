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


class OfflineProtocolTests(unittest.TestCase):
    def test_replay_and_tamper(self):
        from experiments.prompt.audit import check_row, subsets
        from experiments.prompt.compare import STRATEGIES
        from htc.datasets import Document
        tree = TaxonomyManager({k:Node(k,str(k),p) for k,p in enumerate([(),(),(0,),(1,)])})
        item = Input('doc','text','en')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = compare_document(HiEPS(tree,'wos_codes'),item,root,Fake(),'V4',('V4',))[0]['V4']
            row = json.loads(json.dumps(row))
            def read(key):
                return json.loads((root/(key+'.json')).read_text())
            check_row(row,'doc','V4',tree,read,{})
            resources = {k:dict(calls=1,seconds=1) for k in STRATEGIES}
            results = list(subsets([Document(item,((0,2),),{})],[row],tree,resources))
            self.assertEqual(len(results),255)
            self.assertEqual(results[-1]['exact'],int(row['path_valid']==[0,2]))
            row['cost']['calls'] += 1
            with self.assertRaises(ValueError):
                check_row(row,'doc','V4',tree,read,{})

    def test_ambiguous_paths_do_not_force_exit(self):
        from experiments.prompt.policies import ORDER, route, STRATEGIES
        row = dict(path_valid=[1,2],strategies={
            k:dict(output=dict(paths=[[0,2],[1,2]])) for k in ORDER})
        self.assertEqual(route(row,'Progressive',ORDER),([1,2],STRATEGIES))
        for key in ORDER[:2]:
            row['strategies'][key]['output']['paths'] = [[0,2]]
        self.assertEqual(route(row,'Progressive',ORDER),((0,2),ORDER[:2]))

    def test_locked_cohorts(self):
        from experiments.prompt.compare import NAMES
        groups = json.loads(Path('experiments/prompt/cohorts.json').read_text())
        self.assertEqual(set(groups),set(NAMES))
        self.assertEqual(groups['dergipark_tr'],groups['dergipark_en'])
        for group in groups.values():
            self.assertEqual(len(set(group['pilot_100']+group['holdout_100'])),200)

    def test_frozen_plan(self):
        from experiments.prompt.policies import ORDER, validate_plan
        plan = dict(arm='Hybrid',mask=17,order=list(reversed(ORDER)))
        self.assertEqual(validate_plan(plan,'Hybrid'),(17,tuple(reversed(ORDER))))
        with self.assertRaises(ValueError):
            validate_plan(plan,'V4')
        for bad in [dict(mask=0),dict(mask=256),dict(order=[ORDER[0]]*5)]:
            with self.assertRaises(ValueError):
                validate_plan({**plan,**bad},'Hybrid')
