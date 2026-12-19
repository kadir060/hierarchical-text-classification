import os
import re
import tempfile
import unittest
from pathlib import Path

from htc.datasets import Input, load_dataset
from htc.taxonomy import Node, TaxonomyManager
from htc.methods.hieps import HiEPS, STRATEGIES, vote
from htc.methods.hieps.runtime import Session
from htc.methods.hieps.replay import verify


def first(prompt):
    return re.search(r'\b[PN]\d+\b',prompt).group()


class Stub:
    def __init__(self):
        self.n = 0

    def fits(self,prompt,text):
        return True

    def generate(self,prompt,text,seed):
        self.n += 1
        return dict(raw=first(prompt),input_tokens=50,output_tokens=1,limit=False,seconds=.1)


class TestHiEPS(unittest.TestCase):
    def setUp(self):
        self.tree = TaxonomyManager({i:Node(i,str(i),p) for i,p in enumerate(
            [(),(),(0,1),(2,),(1,)])})
        self.model = HiEPS(self.tree,'toy')

    def test_dag_and_stopping(self):
        engine = self.model.engine
        out,_ = engine.run('flatten_single',lambda prompt:'N3','en')
        self.assertEqual(out['paths'],[(0,2,3),(1,2,3)])
        raw = iter(['P0','P0'])
        out,_ = engine.run('parent_single',lambda prompt:next(raw),'tr')
        self.assertEqual(out['paths'],[(0,)])
        raw = iter(['P0||P1','P0||P3','P5'])
        out,_ = engine.run('parent_all',lambda prompt:next(raw),'en')
        self.assertEqual(out['paths'],[(0,),(1,2,3)])

    def test_batches(self):
        calls = []
        def ask(prompt):
            calls.append(prompt)
            return first(prompt)
        ask.fits = lambda prompt:prompt.count('\n')<=2
        out,_ = self.model.engine.run('path_single',ask,'en')
        self.assertGreater(len(calls),1)
        self.assertEqual(out['paths'],[(0,)])
        ask.fits = lambda prompt:False
        with self.assertRaises(ValueError):
            self.model.engine.run('path_all',ask,'en')

    def test_resume(self):
        stub = Stub()
        with tempfile.TemporaryDirectory() as tmp:
            session = Session(tmp,{'dataset':'toy'},stub)
            item = Input('a','article','en')
            a = session.predict(self.model,item)
            n = stub.n
            self.assertEqual(set(a['strategies']),set(STRATEGIES))
            self.assertEqual(session.predict(self.model,item),a)
            self.assertEqual(stub.n,n)
            with self.assertRaises(ValueError):
                session.predict(self.model,Input('a','changed','en'))
            with self.assertRaises(ValueError):
                Session(tmp,{'dataset':'other'},stub)

    def test_short_path_support(self):
        short = dict(output=dict(paths=[(0,)]),layers=[[0],[-1],[-1]])
        long = dict(output=dict(paths=[(0,2,3)]),layers=[[0],[2],[3]])
        for winner,other,path in [(short,long,(0,)),(long,short,(0,2,3))]:
            results = {k:winner for k in STRATEGIES}
            results[STRATEGIES[0]] = other
            self.assertEqual(vote(results,self.tree)[1],path)

    def test_invalid(self):
        result = self.model.predict(Input('x','article','tr'),lambda *_:lambda prompt:'P999999')
        self.assertEqual(result['predicted_paths'],[])

    @unittest.skipUnless(os.getenv('HIEPS_PROCESSED'),'Set HIEPS_PROCESSED to data/processed')
    def test_releases(self):
        for name in ('amazon','dbpedia','interpress','dergipark_tr','dergipark_en'):
            data = load_dataset(Path(os.environ['HIEPS_PROCESSED'])/name)
            model = HiEPS(data.taxonomy,name)
            for row in data.select('smoke_10'):
                result = model.predict(row.features,lambda *_:first)
                self.assertEqual(tuple(result['strategies']),STRATEGIES)
                self.assertTrue(result['predicted_paths'])
                for strategy in result['strategies'].values():
                    paths = strategy['output']['paths']
                    self.assertTrue(paths)
                    self.assertTrue(all(data.taxonomy.is_valid_path(p) for p in paths))
            del data

    @unittest.skipUnless(os.getenv('WOS_ARCHIVE'),'Set WOS_ARCHIVE to pilot ZIP')
    def test_archive(self):
        verify(Path(os.environ.get('HIEPS_PROCESSED','data/processed'))/'wos',os.environ['WOS_ARCHIVE'])
