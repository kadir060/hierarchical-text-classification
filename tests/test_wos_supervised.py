import json
import os
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from htc.adapters.wos_supervised import category, convert, select, text_key

LABELS = {('medical science', 'asthma'): (1, 10), ('medical science', 'atrial fibrillation'): (1, 11),
          ('psychology', 'depression'): (6, 60)}


class WosSupervisedTest(unittest.TestCase):
    def test_category(self):
        self.assertEqual(category('Medical ', ' Asthma  ', LABELS), (1, 10))
        self.assertEqual(category('Medical', 'Depression', LABELS), (1, 11))
        self.assertEqual(category('Psychology', 'Depression', LABELS), (6, 60))
        self.assertIsNone(category('Medical', 'Outdoor Health', LABELS))
        with self.assertRaisesRegex(ValueError, 'Unknown domain'):
            category('Law', 'Asthma', LABELS)

    def test_select(self):
        rows = [('Medical', 'Asthma', 'Seen in  evaluation: yes.'),
                ('Medical', 'Asthma', 'Keep me'),
                ('Medical', 'Asthma', 'keep me!'),
                ('Medical', 'Outdoor Health', 'No category'),
                ('Medical', 'Asthma', 'Disputed'),
                ('Psychology', 'Depression', 'disputed')]
        stats = Counter()
        kept = list(select(rows, {text_key('seen in evaluation yes'): (1, 10)}, LABELS, stats))
        self.assertEqual(kept, [(1, 'Keep me', (1, 10))])
        self.assertEqual(stats, dict(evaluation_overlap=1, evaluation_texts_found=1,
                                     evaluation_label_agrees=1, duplicate=2, label_conflict=1,
                                     outside_taxonomy=1))

    @unittest.skipUnless(os.getenv('WOS_SOURCE') and os.getenv('WOS_WORKBOOK'),
                         'Set WOS_SOURCE to HiEPS/data/wos and WOS_WORKBOOK to Data.xlsx')
    def test_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = convert(Path(os.environ['WOS_SOURCE']), Path(os.environ['WOS_WORKBOOK']), Path(tmp)/'out')
        self.assertEqual({k: len(v) for k, v in data.splits.items()},
                         dict(train=38014, development=4223, test=4698, pilot_100=100, smoke_10=10))
        texts = {name: {text_key(d.features.text) for d in data.select(name)}
                 for name in ('train', 'development', 'test')}
        self.assertEqual(sum(map(len, texts.values())), len(set.union(*texts.values())))
        lock = json.loads((Path(__file__).parents[1]/'experiments/prompt/cohorts.json').read_text())['wos']
        self.assertEqual(data.splits['pilot_100'], lock['pilot_100'])
        self.assertTrue(set(lock['holdout_100']) <= set(data.splits['test']))
