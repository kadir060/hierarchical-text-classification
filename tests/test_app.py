import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from htc.app.engine import best_path, summarize, windows
from htc.app.news import Provider, entries, fresh, same_site
from htc.app.store import Store, analytics
from htc.taxonomy import Node, TaxonomyManager

NODES = [dict(id=0, name='Spor', parents=[]), dict(id=1, name='Futbol', parents=[0]),
         dict(id=2, name='Basketbol', parents=[0]), dict(id=3, name='Ekonomi', parents=[])]
TREE = TaxonomyManager({n['id']: Node(n['id'], n['name'], tuple(n['parents'])) for n in NODES})
RSS = '''<rss><channel>
<item><link>https://a.example/1</link><title>Bir</title><description>&lt;p&gt;Kısa  özet&lt;/p&gt;</description></item>
<item><link>https://other.example/2</link><title>İki</title><description>x</description></item>
<item><link>https://a.example/private/3</link><title>Üç</title><description>y</description></item>
<item><link>https://a.example/4</link><title>Dört</title><description>z</description></item></channel></rss>'''.encode()


def result(path, confidence=.9, model='m'):
    return dict(model=model, path=path, names=[TREE.nodes[i].name for i in path], confidence=confidence, milliseconds=5)


class EngineTest(unittest.TestCase):
    def test_best_path(self):
        p = {0: .9, 1: .2, 2: .3, 3: .4}
        self.assertEqual(best_path(p, TREE, mixed=False), [0, 2])
        self.assertEqual(best_path(p, TREE, mixed=True), [0])
        self.assertEqual(best_path({0: .1, 1: .9, 2: 0, 3: .2}, TREE, mixed=True), [3])

    def test_windows(self):
        self.assertEqual(windows(list(range(5)), 2), [[0, 1], [2, 3], [4]])
        self.assertEqual(windows(list(range(5)), 2, limit=2), [[0, 1], [2, 3]])
        self.assertEqual(windows([], 2), [[]])

    def test_summary(self):
        text = 'Galatasaray maçı kazandı. Hava güzeldi. Galatasaray maçı farklı kazandı. Taraftar Galatasaray maçı için geldi. Bitti.'
        summary = summarize(text)
        self.assertEqual(summary, 'Galatasaray maçı kazandı. Galatasaray maçı farklı kazandı. Taraftar Galatasaray maçı için geldi.')
        self.assertEqual(summarize('Tek cümle. Tek cümle.'), 'Tek cümle.')


class StoreTest(unittest.TestCase):
    def test_feedback_and_analytics(self):
        store = Store(':memory:')
        a = store.add(result([0, 1]), 'd', 'manual text ' * 60)
        b = store.add(result([0, 2], .4), 'd', 'provider text ' * 60, 'trt', 'https://a.example/1', 'Bir')
        self.assertIsNone(store.add(result([0, 2]), 'd', 'again', 'trt', 'https://a.example/1'))
        self.assertTrue(store.known('https://a.example/1', 'm'))
        self.assertIsNone(store.get(b)['text'])                # provider text is not kept
        self.assertLessEqual(len(store.get(b)['excerpt']), 280)
        store.rate(a, True)
        store.rate(b, False, [0, 1], ['Spor', 'Futbol'])
        report = analytics(store.rows())
        self.assertEqual((report['total'], report['rated'], report['correct']), (2, 2, 1))
        self.assertEqual([(r['level'], r['correct'], r['rated']) for r in report['levels']], [(1, 2, 2), (2, 1, 2)])
        self.assertEqual(report['confusion'], [dict(predicted='Spor > Basketbol', corrected='Spor > Futbol', count=1)])
        self.assertEqual([r['id'] for r in store.rows('news')], [b])
        self.assertEqual(analytics([])['total'], 0)


class NewsTest(unittest.TestCase):
    def test_fresh_respects_rules(self):
        class Client:
            asked = []
            def allowed(self, url):
                return 'private' not in url
            def get(self, url):
                self.asked.append(url)
                return RSS if url.endswith('feed') else b'<nav><p>menu</p></nav><div class="x"><p>Uzun haber metni.</p><p>Devam eden metin.</p></div>'
        if not importlib.util.find_spec('bs4'):
            self.skipTest('Install the app extra')
        client = Client()
        provider = Provider('p', 'P', 'https://a.example/feed', 'd', 'div.x')
        items = list(fresh(provider, client, lambda url: url.endswith('/4'), 5))
        self.assertEqual([(i['url'], i['text']) for i in items],
                         [('https://a.example/1', 'Uzun haber metni.\nDevam eden metin.')])
        self.assertEqual(client.asked, ['https://a.example/feed', 'https://a.example/1'])

    def test_parsing(self):
        self.assertEqual(entries(RSS)[0], dict(url='https://a.example/1', title='Bir', text='Kısa özet'))
        with self.assertRaises(ValueError):
            entries(b'<!DOCTYPE x [<!ENTITY a "b">]><rss/>')
        self.assertFalse(same_site('http://a.example/1', 'https://a.example/feed'))


@unittest.skipUnless(importlib.util.find_spec('fastapi') and importlib.util.find_spec('httpx'), 'Install the app extra and httpx')
class ServerTest(unittest.TestCase):
    def test_api(self):
        from fastapi.testclient import TestClient
        from htc.app.server import Poller, create_app
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            (data/'d').mkdir()
            (data/'d/taxonomy.json').write_text(json.dumps(dict(nodes=NODES)))

            class Fake:
                def __init__(self):
                    self.data = data
                def available(self):
                    return {'m': dict(name='m', dataset='d', encoder='e', graph='bert', micro_f1=.5, macro_f1=.4)}
                def classify(self, name, text):
                    return dict(result([0, 1]), levels=[], tokens=3, windows=1, truncated=False)
            store, engine = Store(':memory:'), Fake()
            web = TestClient(create_app(engine, store, Poller(engine, store)))
            self.assertIn('Hierarchical', web.get('/').text)
            self.assertEqual(len(web.get('/api/taxonomy/m').json()), 4)
            self.assertEqual(web.get('/api/taxonomy/none').status_code, 404)
            self.assertEqual(web.post('/api/classify', json=dict(text='short', model='m')).status_code, 422)
            made = web.post('/api/classify', json=dict(text='=A long enough article text.', model='m')).json()
            rate = lambda **k: web.post('/api/feedback', json=dict(prediction=made['id'], **k)).status_code
            self.assertEqual(rate(correct=False, path=[1]), 422)     # not a full path
            self.assertEqual(rate(correct=False, path=[0, 1]), 422)  # same as the prediction
            self.assertEqual(rate(correct=False, path=[0, 2], note='=1+1'), 200)
            self.assertEqual(web.get('/api/analytics').json()['confusion'][0]['corrected'], 'Spor > Basketbol')
            self.assertIn("'=1+1", web.get('/api/export.csv').text)
            self.assertEqual(web.post('/api/news/refresh', json={}).json(), dict(added=0))
            self.assertIn('No trained model', web.get('/api/models').json()['providers'][0]['error'])
