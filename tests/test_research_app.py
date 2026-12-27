import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data/processed'


@unittest.skipUnless(importlib.util.find_spec('fastapi') and importlib.util.find_spec('httpx'), 'Install app and httpx')
class ResearchTest(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        from htc.app.engine import Engine
        from htc.app.server import create_app, Poller
        from htc.app.store import Store
        store = Store(':memory:')
        engine = Engine(ROOT/'results/hgclr',DATA)
        self.web = TestClient(create_app(engine,store,Poller(engine,store)))

    def test_research(self):
        d = self.web.get('/api/research').json()
        self.assertEqual(len(d['scores']),42)
        self.assertEqual(len(d['contrasts']),105)
        self.assertEqual(self.web.get('/api/research/tree/unknown').status_code,404)
        if not d['live']:
            self.assertEqual(self.web.post('/api/research/live/wos',json={'text':'a'*50}).status_code,503)

    def test_replay(self):
        from htc.app.research import ARCHIVE, BOOK, NAMES, evaluate, replay_data, read_taxonomy
        if not ARCHIVE.exists() or not BOOK.exists() or not DATA.exists():
            self.skipTest('Private bundles and processed datasets required')
        from htc.evaluation import scores
        from htc.app.live import Progressive, ORDERS
        from types import SimpleNamespace
        from collections import Counter
        totals = Counter()
        d = self.web.get('/api/research').json()
        for name in NAMES:
            tree = read_taxonomy(DATA/name/'taxonomy.json')
            examples = replay_data(name)
            self.assertEqual(len(examples),100)
            self.assertEqual(self.web.get('/api/research/example/'+name+'/1').status_code,200)
            paths = {}
            for doc,row in examples:
                gold = doc['paths']
                result = evaluate(name,tree,row,gold[0])
                def recorded(key,ask,lang):
                    ask(key)
                    r=row['strategies'][key]
                    return r['output'],r['layers']
                model=SimpleNamespace(tree=tree,engine=SimpleNamespace(run=recorded))
                item=SimpleNamespace(id=doc['id'],text=doc['text'],language=doc['language'])
                for m, order in ORDERS.items():
                    calls=[]
                    actual=Progressive(model,order).predict(item,lambda *args:calls.append)
                    expected=result['methods'][m]
                    self.assertEqual(list(actual['path_valid']),expected['ids'])
                    self.assertCountEqual(calls,expected['used'])
                    totals[m]+=int(len(calls)<8)
                for m,item in result['methods'].items():
                    paths.setdefault(m,[]).append((gold,[item['ids']] if item['ids'] else []))
            for r in d['scores']:
                if r['dataset']==name:
                    stats = scores(paths[r['method']],tree)
                    self.assertAlmostEqual(stats['micro_f1']*100,float(r['micro_pct']),delta=.00006)
                    self.assertEqual(stats['exact'],int(r['exact']))

        self.assertEqual(totals,{'AP':403,'AP tuned':396})

    @unittest.skipUnless((DATA/'wos/taxonomy.json').exists(),'Processed WOS required')
    def test_local_inference_contract(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from htc.app.research import research
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        class Fake:
            def encode(self,args):
                return SimpleNamespace(shape=(1,100))

            def generate(self,*args):
                return dict(raw='["NONE"]',input_tokens=100,output_tokens=3,limit=0,seconds=.5)

        app = FastAPI()
        with patch.dict('os.environ',HIEPS_LIVE='1'):
            app.include_router(research(DATA))
        with patch('htc.app.research.gpu',return_value=Fake()):
            result = TestClient(app).post('/api/research/live/wos',
                    json={'text':'An example abstract for a classifier smoke test.'})
        self.assertEqual(result.status_code,200,result.text)
        self.assertEqual(len(result.json()['methods']),6)
        self.assertEqual(len(result.json()['proposals']),8)
        self.assertNotIn('gold',result.json())
