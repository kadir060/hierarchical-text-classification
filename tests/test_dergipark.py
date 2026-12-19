import os
import unittest
from pathlib import Path

from htc.datasets import load_dataset


class DergiparkTest(unittest.TestCase):
    def test_filter(self):
        from htc.adapters.dergipark import resolve
        nodes = {1:dict(path=[1]),2:dict(path=[1,2]),3:dict(path=[1,3])}
        names = {'a':{1},'b':{2},'c':{3},'amb':{2,3},'tr':{2}}
        def check(tags):
            return resolve(tags.split(),nodes,names)
        self.assertEqual(check('a b tr'),('kept',[1,2]))
        self.assertEqual(check('a'),('kept',[1]))
        self.assertEqual(check('b c')[0],'multiple_paths')
        self.assertEqual(check('b amb')[0],'ambiguous')
        self.assertEqual(check('b x')[0],'unknown_extra')
        self.assertEqual(check('amb')[0],'no_unique_match')
        self.assertEqual(check('')[0],'no_tags')

    @unittest.skipUnless(os.getenv('DERGIPARK_DATA'),'Set DERGIPARK_DATA to data/processed')
    def test_parallel(self):
        root=Path(os.environ['DERGIPARK_DATA'])
        tr,en=[load_dataset(root/f'dergipark_{lang}') for lang in ('tr','en')]
        self.assertEqual(tr.splits,en.splits)
        self.assertEqual(tr.documents.keys(),en.documents.keys())
        self.assertEqual(len(tr.documents),93205)
        self.assertEqual(len(tr.nodes),2182)
        self.assertEqual({i:n.parents for i,n in tr.nodes.items()},
                         {i:n.parents for i,n in en.nodes.items()})
        journals={}
        for split,n in [('train',77472),('development',5797),('test',9936)]:
            self.assertEqual(len(tr.splits[split]),n)
            for doc in tr.select(split):
                other=en.documents[doc.features.id]
                self.assertEqual((doc.features.language,other.features.language),('tr','en'))
                self.assertEqual(doc.paths,other.paths)
                self.assertEqual(len(doc.paths),1)
                code=doc.metadata['journal_code']
                self.assertEqual(journals.setdefault(code,split),split)
        self.assertTrue(set(tr.splits['pilot_100']) <= set(tr.splits['test']))
        self.assertEqual(tr.splits['smoke_10'],tr.splits['pilot_100'][:10])
