import csv
import unittest
from pathlib import Path
from types import SimpleNamespace

from experiments.prompt.compare import NAMES
from experiments.prompt.strategy_selection import Study, candidates
from htc.datasets import Input
from htc.methods.hieps import HiEPS
from htc.methods.hieps_ss import AMAZON, FULL, HiEPSSS, keys, select
from htc.taxonomy import Node, TaxonomyManager


class StrategySelection(unittest.TestCase):
    def test_static_order_and_boundary(self):
        # Removing the first two strategies would lose exactly one point.
        values = {7:.625,6:.63,5:.625,3:.61,4:.615}
        mask,ranking,steps = select(values.__getitem__,7)
        self.assertEqual(mask,6)
        self.assertEqual([r['strategy'] for r in ranking],list(keys(7)))
        self.assertEqual([r['accepted'] for r in steps],[True,False])
        self.assertEqual(steps[-1]['drop_pp'],1)

    def test_ties_and_empty(self):
        self.assertEqual(select(lambda m:.5,7)[0],4)
        self.assertEqual(select(lambda m:.5,7,tie_costs=dict(zip(keys(7),[1,2,3])))[0],1)
        self.assertEqual(select(lambda m:.5,1),(1,[],[]))
        self.assertEqual(select(lambda m:.8 if m==7 else .78,7)[0],7)
        for bad in (0,256,True):
            with self.assertRaises(ValueError):
                select(lambda m:.5,bad)
        with self.assertRaises(ValueError):
            select(lambda m:float('nan'))

    def test_predict_skips_removed_strategies(self):
        tree = TaxonomyManager({0:Node(0,'root',()),1:Node(1,'leaf',(0,))})
        model = HiEPS(tree,'example')
        seen = []
        def backend(uid,key,text):
            seen.append(key)
            return lambda prompt:'N1' if key.startswith('flatten') else 'P1'
        item = Input('abc','document','en')
        result = HiEPSSS(model,17).predict(item,backend)
        self.assertEqual(seen,['path_single','flatten_single'])
        self.assertEqual(result['path_valid'],(0,1))
        self.assertEqual(HiEPSSS(model,FULL).predict(item,backend),model.predict(item,backend))

    def test_holdout_has_no_search(self):
        meta = dict(model='test',revision='abc',temperature=.5,seed=42,context=8192,
                    max_new=64,arm='V4',split='pilot_100',tag='abc-pilot_100-V4')
        plan = Study(meta).plan
        plan['masks'] = {name:{str(m):1 for m in candidates(name)} for name in NAMES}
        holdout = dict(meta,split='holdout_100',tag='def-holdout_100-V4')
        study = Study(holdout,plan)
        docs = [SimpleNamespace(features=SimpleNamespace(id=i))
                for i in study.cohorts['amazon']['holdout_100']]
        calls = []
        def score(m):
            calls.append(m)
            return dict(micro_f1=.5,seconds=1)
        resources = {k:dict(input_tokens=1,output_tokens=1) for k in keys(FULL)}
        reports = {}
        study.evaluate('amazon',docs,score,resources,reports)
        self.assertEqual(calls,[FULL,1,AMAZON])
        self.assertEqual(set(reports),{'ss_summary'})
        with self.assertRaises(ValueError):
            Study(dict(holdout,arm='Hybrid'),plan)
        plan['masks']['amazon'][str(AMAZON)] = 16
        with self.assertRaises(ValueError):
            Study(holdout,plan)

    def test_wos_matches_independent_sweep(self):
        root = Path('experiments/wos100')
        with (root/'pvv.csv').open() as f:
            sweep = {int(r['mask']):r for r in csv.DictReader(f)}
        mask,_,_ = select(lambda m:float(sweep[m]['micro']))
        with (root/'selection/summary.csv').open() as f:
            full,fit,oof = csv.DictReader(f)
        self.assertEqual(mask,int(fit['mask']))
        for key in ('micro','macro','exact','seconds','calls','output_tokens'):
            self.assertAlmostEqual(float(fit[key]),float(sweep[mask][key]))
        self.assertEqual(float(oof['micro']),.605)
