import csv
import unittest
from pathlib import Path

from experiments.wos100.flatten_prefix import prefix, CAPS


class PrefixReplay(unittest.TestCase):
    def test_delimiter_cost(self):
        self.assertEqual(prefix('A||A||unknown||C',3),('A||A||unknown','A||A||unknown||'))
        self.assertEqual(prefix('A||||B||C',2),('A||||B','A||||B||'))

    def test_short_and_missing(self):
        for k in (None,2,5):
            self.assertEqual(prefix('A||B||',k),('A||B||','A||B||'))
        self.assertEqual(prefix('A||B',0),('',''))
        with self.assertRaises(ValueError):
            prefix('A',-1)

    def test_original_and_omission(self):
        root = Path(__file__).parent
        with (root/'flatten/summary.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows),2*len(CAPS))
        for rule,file in [('path_valid','pvv'),('majority','mv')]:
            with (root/(file+'.csv')).open() as f:
                sweep = {r['mask']:r for r in csv.DictReader(f)}
            results = {r['cap']:r for r in rows if r['vote']==rule}
            for cap,mask in [('full','255'),('omit','223')]:
                for key in ('micro','macro','exact','valid','seconds','output_tokens'):
                    self.assertAlmostEqual(float(results[cap][key]),float(sweep[mask][key]))
            for row in results.values():
                self.assertAlmostEqual(float(row['exact'])*100,
                    float(results['full']['exact'])*100+int(row['wins'])-int(row['losses']))
            self.assertEqual([int(results[k]['flat_tokens']) for k in ('3','5','10','20')],
                             [1063,1775,3543,6811])
