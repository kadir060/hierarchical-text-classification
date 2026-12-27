import csv
import unittest
from pathlib import Path


def rows(name):
    with (Path(__file__).resolve().parents[1]/'experiments/holdout'/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


class HoldoutResults(unittest.TestCase):
    def test_totals(self):
        table = rows('comparison')
        self.assertEqual(len(table),42)
        for r in table:
            if r['dataset']!='mean':
                continue
            group = [t for t in table if t['method']==r['method'] and t['dataset']!='mean']
            self.assertEqual(len({t['dataset'] for t in group}),6)
            for key in ('calls','input_tokens','output_tokens','exact','abstain','changed'):
                self.assertEqual(sum(int(t[key]) for t in group),int(r[key]))
            self.assertAlmostEqual(sum(float(t['micro_pct']) for t in group)/6,float(r['micro_pct']),delta=.00011)

    def test_paired(self):
        scores = {(r['dataset'],r['method']):r for r in rows('comparison')}
        pairs = rows('contrasts')
        self.assertEqual(len(pairs),105)
        for r in pairs:
            a,b = (scores[r['dataset'],r[k]] for k in ('method','reference'))
            self.assertEqual(int(a['exact'])-int(b['exact']),int(r['gains'])-int(r['losses']))
            self.assertAlmostEqual(float(a['micro_pct'])-float(b['micro_pct']),float(r['delta_pp']),delta=.00011)
            self.assertLessEqual(float(r['lo']),float(r['hi']))

    def test_exits(self):
        self.assertEqual(len(rows('exits')),12)
        for r in rows('exits'):
            self.assertEqual(sum(int(v) for k,v in r.items() if k.startswith('stage_')),100)
