import csv
import unittest
from pathlib import Path


def rows(name):
    with (Path(__file__).resolve().parents[1]/'experiments'/'pilot'/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


class PilotTests(unittest.TestCase):
    def test_cases(self):
        cases = rows('cases')
        self.assertEqual(len({(r['dataset'], r['index']) for r in cases}), 600)
        self.assertEqual(sum(int(r['calls']) for r in cases), 20444)
        self.assertEqual(sum(int(r['exact']) for r in cases), 240)
        self.assertEqual([r['dataset'] for r in cases if r['prediction']=='(empty)'], ['amazon']*5)

    def test_frontier(self):
        grid = rows('common')
        self.assertEqual(len(set(r['key'] for r in grid)), 377)
        best = -1
        expected = []
        for r in sorted(grid, key=lambda r:(float(r['seconds']), -float(r['micro']))):
            if float(r['micro']) > best:
                expected.append(r)
                best = float(r['micro'])
        self.assertEqual(expected, [r for r in rows('frontier') if r['dataset']=='mean'])

    def test_accounting(self):
        compare = rows('comparison')
        exits = rows('exits')
        for r in compare:
            d, m = r['dataset'], r['method']
            baseline = next(t for t in compare if t['dataset']==d and t['method']=='Full')
            self.assertEqual(int(r['exact']), int(baseline['exact'])+int(r['gains'])-int(r['losses']))
            if m in ('AP','AP tuned','A2','A3') and d!='mean':
                group = [t for t in exits if (t['dataset'], t['method'])==(d,m)]
                self.assertEqual(sum(int(t['n']) for t in group), 100)
                self.assertEqual(sum(int(t['exact']) for t in group), int(r['exact']))
