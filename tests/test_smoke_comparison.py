import csv
import unittest
from pathlib import Path

from experiments.prompt.compare import STRATEGIES

REPORT = Path(__file__).resolve().parents[1]/'experiments/prompt/comparison'


def rows(name):
    with (REPORT/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


class ComparisonReport(unittest.TestCase):
    def test_arm_accounting(self):
        strategies = rows('strategies')
        self.assertEqual(len(strategies),96)
        for total in rows('unique_cost'):
            selected = [r for r in strategies if r['dataset']==total['dataset'] and
                        (r['arm']=='V4' or r['strategy'].endswith('_all'))]
            for key in ('calls','seconds','input_tokens','output_tokens','malformed','limit'):
                self.assertAlmostEqual(sum(float(r[key]) for r in selected),float(total[key]))

    def test_controls_and_coverage(self):
        for r in rows('overview'):
            def same(t):
                return t['dataset']==r['dataset'] and t['arm']==r['arm']
            full, = [t for t in rows('controls') if same(t) and t['policy']=='full']
            pvv, = [t for t in rows('summary') if same(t) and t['vote']=='path_valid']
            for key in ('micro_f1','exact','valid','seconds','calls'):
                self.assertAlmostEqual(float(full[key]),float(pvv[key]))
            paths = list(filter(same,rows('paths')))
            self.assertEqual(len(paths),10)
            self.assertEqual(sum(int(p['exact']) for p in paths),int(pvv['exact']))
            self.assertEqual(int(r['baseline_exact'])+int(r['gains'])-int(r['losses']),int(r['exact']))
            for s in filter(same,rows('routing')):
                self.assertEqual(int(s['proposed']),sum(int(p[s['strategy']]) for p in paths))
                self.assertIn(s['strategy'],STRATEGIES)
                if not s['strategy'].startswith('parent'):
                    self.assertEqual(int(s['shown'])+int(s['negative']),int(s['calls']))
