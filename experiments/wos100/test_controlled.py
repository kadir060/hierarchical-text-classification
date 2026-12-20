import csv
import json
import unittest
from pathlib import Path

from experiments.wos100.controlled.runner import CAPS, NameMask, messages, parse
from htc.methods.hieps.templates import TELE


class Tokenizer:
    eos_token_id = 0

    def encode(self,s,add_special_tokens=False):
        return [1] if s=='||' else list(map(ord,s))

    def decode(self,ids):
        return ''.join(map(chr,ids))


class FlattenTests(unittest.TestCase):
    def test_controls(self):
        def prompt(v):
            return messages(v,['A','B'],['R','R'],'x\ny')
        base = prompt('F0')
        self.assertEqual(base,[dict(role='user',content=TELE['all'].format('A, B')),
                               dict(role='user',content='x y')])
        for v in ['F6','F7']:
            self.assertEqual(prompt(v),base)
        self.assertEqual(prompt('F1')[0]['content'].replace('directly relevant','all possible'),
                         base[0]['content'])
        self.assertEqual(prompt('F3')[0],dict(base[0],role='system'))
        self.assertEqual(len(prompt('F2')),1)
        for v,n in CAPS.items():
            self.assertTrue(prompt(v)[0]['content'].startswith(base[0]['content']))
            self.assertIn(f'at most {n} ',prompt(v)[0]['content'])

    def test_mask(self):
        m = NameMask(Tokenizer(),['a','abc','d'],0)
        self.assertEqual(set(m.allowed([])),{97,100})
        self.assertEqual(set(m.allowed([97])),{0,1,98})
        self.assertEqual(m.allowed([97,98]),[99])
        self.assertEqual(set(m.allowed([97,1,97])),{0,1,98})

    def test_format(self):
        self.assertEqual(parse('["a","b"]','F5'),(['a','b'],True))
        self.assertEqual(parse('["a",','F5'),([],False))
        self.assertEqual(parse('a||a||','F4'),(['a','a'],True))

    def test_sample(self):
        with (Path(__file__).parent/'controlled/manifest.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows),20)
        self.assertEqual(len({r['id'] for r in rows}),20)
        self.assertEqual(sum(r['limit']=='True' for r in rows),12)
