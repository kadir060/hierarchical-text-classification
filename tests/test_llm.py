import importlib.util
import json
import random
import tempfile
import unittest
from pathlib import Path

from experiments.prompt.policies import route
from htc.app import llm
from htc.app.store import Store
from htc.methods.hieps import STRATEGIES
from htc.taxonomy import Node, TaxonomyManager

NODES = [dict(id=0, name='Spor', parents=[]), dict(id=1, name='Futbol', parents=[0]),
         dict(id=2, name='Basketbol', parents=[0]), dict(id=3, name='Ekonomi', parents=[]),
         dict(id=4, name='Borsa', parents=[3])]
TREE = TaxonomyManager({n['id']: Node(n['id'], n['name'], tuple(n['parents'])) for n in NODES})


class Fake(llm.Client):
    """Answers every menu with the first line that contains a wanted word."""
    def __init__(self, *wanted, broken=0):
        super().__init__('key', 'fake')
        self.wanted, self.broken, self.asked = wanted, broken, []

    def chat(self, args, max_tokens, temperature=.5, seed=None):
        if not self.allow():
            raise llm.LLMError('limit')
        self.asked.append(args)
        usage = dict(total_tokens=10, cost=.001)
        if self.broken:
            self.broken -= 1
            return 'Sure, here is the answer', usage
        for word in self.wanted:
            for line in args[-1]['content'].splitlines():
                if word in line and 'Metin' not in line and line.split()[0 if line.strip()[0] in 'PN' else 1] != '-':
                    return json.dumps([next(t for t in line.split() if t[0] in 'PN' and t[1:].isdigit())]), usage
        return '["NONE"]', usage


class PolicyTest(unittest.TestCase):
    def test_remote_context_rejection_splits_without_repeating(self):
        from unittest.mock import patch
        from io import BytesIO
        from urllib.error import HTTPError
        error = HTTPError('https://example.org',400,'Bad Request',{},
                          BytesIO(b'{"error":{"metadata":{"raw":"maximum context length"}}}'))
        with patch('urllib.request.urlopen',side_effect=error) as send:
            with self.assertRaises(llm.ContextOverflow):
                llm.Client('test').chat([],64)
            self.assertEqual(send.call_count,1)

        class Limited(Fake):
            rejected = None

            def chat(self,args,*a,**kw):
                if self.rejected is None:
                    self.rejected = args
                    raise llm.ContextOverflow
                return super().chat(args,*a,**kw)

        client = Limited('Futbol','Spor')
        model = llm.HiEPS(TREE,'interpress')
        def ask(prompt):
            return client.chat([dict(content=prompt)],64)[0]
        result,_ = model.engine.run('flatten_single',ask,'tr')
        self.assertEqual(list(result['paths'][0]),[0,1])
        self.assertNotIn(client.rejected,client.asked)


    def test_early_exit_matches_study(self):
        order, draw = llm.tuned_order(), random.Random(1)
        choices = [[], [(0, 1)], [(0, 2)], [(3, 4)], [(0, 1), (3, 4)]]
        for _ in range(500):
            rows = {k: dict(output=dict(paths=draw.choice(choices))) for k in STRATEGIES}
            path, used = route(dict(strategies=rows, path_valid='full'), 'Progressive', order)
            mine = next(((p, order[:n]) for n in range(2, 6) if (p := llm.agreed(rows, order[:n]))), ('full', STRATEGIES))
            self.assertEqual(mine, (path, used))

    def test_agreement_stops_after_two(self):
        client = Fake('Futbol', 'Spor')
        r = llm.classify(client, 'interpress', TREE, 'Metin bir maç hakkında.')
        self.assertEqual((r['path'], r['names'], len(r['steps']), r['early']), ([0, 1], ['Spor', 'Futbol'], 2, True))
        self.assertEqual((r['confidence'], r['calls'], r['cost']), (1, len(client.asked), round(.001 * r['calls'], 6)))

    def test_invalid_reply_is_retried_and_abstention_is_empty(self):
        good = llm.classify(Fake('Futbol', 'Spor'), 'interpress', TREE, 'Metin bir maç hakkında.')
        r = llm.classify(Fake('Futbol', 'Spor', broken=1), 'interpress', TREE, 'Metin bir maç hakkında.')
        self.assertEqual((r['path'], r['calls']), ([0, 1], good['calls'] + 1))
        r = llm.classify(Fake(), 'interpress', TREE, 'Metin bir şey hakkında.')
        self.assertEqual((r['path'], len(r['steps']), r['confidence']), ([], 8, 0))

    def test_summary_context_error(self):
        from unittest.mock import Mock
        client = Mock()
        client.chat.side_effect = llm.ContextOverflow
        with self.assertRaisesRegex(llm.LLMError, 'Shorten'):
            llm.insights(client, 'An example document for a summary.')

    def test_insights_drop_invented_names(self):
        client = Fake()
        client.chat = lambda *a, **k: ('```json\n' + json.dumps(dict(summary='Özet.', entities=[
            dict(text='Ankara', type='location'), dict(text='Paris', type='location'), dict(text='AA', type='?')])) + '\n```', {})
        r = llm.insights(client, 'AA muhabiri Ankara için yazdı.')
        self.assertEqual(r['entities'], [dict(text='Ankara', type='location'), dict(text='AA', type='other')])
        client.chat = lambda *a, **k: ('no json', {})
        with self.assertRaises(llm.LLMError):
            llm.insights(client, 'metin')

    def test_settings_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp)/'.env'
            file.write_text('# note\nHTC_TEST_A = "x=1"\nHTC_TEST_B=2\n', encoding='utf-8')
            values = llm.settings(file)
            self.assertEqual((values['HTC_TEST_A'], values['HTC_TEST_B']), ('x=1', '2'))

    def test_daily_limit(self):
        store = Store(':memory:')
        self.assertEqual([store.take_call(2) for _ in range(3)], [True, True, False])
        self.assertEqual(store.calls_today(), 2)


@unittest.skipUnless(importlib.util.find_spec('fastapi') and importlib.util.find_spec('httpx'), 'Install the app extra and httpx')
class SiteTest(unittest.TestCase):
    def site(self, tmp, trained=True, **options):
        from fastapi.testclient import TestClient
        from htc.app.server import Poller, create_app
        data = Path(tmp)
        (data/'interpress').mkdir(exist_ok=True)
        (data/'interpress/taxonomy.json').write_text(json.dumps(dict(nodes=NODES)))

        class Engine:
            def __init__(self):
                self.data = data
            def available(self):
                if not trained: return {}
                return {'m': dict(name='m', dataset='interpress', encoder='e', graph='bert', micro_f1=.5, macro_f1=.4)}
        store = Store(':memory:')
        return TestClient(create_app(Engine(), store, Poller(Engine(), store), **options)), store

    def test_openrouter_policies_and_privacy(self):
        with tempfile.TemporaryDirectory() as tmp:
            web, store = self.site(tmp, client=Fake('Futbol','Spor'), daily=200)
            doc = dict(text='Metin bir maç hakkında yazıldı.', model='hieps-interpress', title='Private')
            self.assertEqual(web.post('/api/hieps', json=dict(doc,policy='other')).status_code,422)
            self.assertEqual(store.calls_today(),0)
            for policy in ('AP','AP tuned','212','214','SS','Full','all'):
                r = web.post('/api/hieps', json=dict(doc,policy=policy)).json()
                self.assertEqual(r['calls'],sum(s['calls'] for s in r['steps']))
                self.assertEqual(len(r['steps'])+len(r['skipped']),8)
                self.assertEqual(r['early'],policy.startswith('AP'))
                row = store.get(r['id'])
                self.assertEqual((row['policy'],row['llm']),(policy,'fake'))
                self.assertEqual((row['title'],row['text'],row['excerpt']),(None,None,''))
                if policy=='Full':
                    full = r['calls']
            self.assertEqual(r['calls'],full)
            self.assertEqual(len(r['comparison']),6)
            self.assertEqual(r['comparison']['AP']['calls'],2)
            saved = web.post('/api/hieps', json=dict(doc,save_text=True)).json()
            self.assertEqual(store.get(saved['id'])['text'],doc['text'])
            self.assertEqual(web.get('/api/status').json()['taxonomies']['interpress'],5)
            self.assertEqual(web.post('/api/history/clear',json={}).status_code,403)
            count = store.calls_today()
            self.assertEqual(web.post('/api/history/clear',json={'confirm':'clear-manual'}).json()['deleted'],8)
            self.assertEqual(store.calls_today(),count)

    def test_hieps_feedback_and_limit(self):
        text = dict(text='Metin bir maç hakkında yazıldı.', model='hieps-interpress')
        with tempfile.TemporaryDirectory() as tmp:
            web, store = self.site(tmp)
            self.assertEqual(web.post('/api/hieps', json=text).status_code, 503)
            web, store = self.site(tmp, client=Fake('Futbol', 'Spor'), daily=6)
            made = web.post('/api/hieps', json=text).json()
            self.assertEqual(made['names'], ['Spor', 'Futbol'])
            self.assertEqual(web.post('/api/hieps', json=dict(text, model='hieps-../x')).status_code, 404)
            self.assertEqual(len(web.get('/api/taxonomy/hieps-interpress').json()), 5)
            self.assertEqual(web.post('/api/feedback', json=dict(prediction=made['id'], correct=False, path=[0, 2])).status_code, 200)
            self.assertEqual(web.get('/api/analytics', params=dict(model='hieps-interpress')).json()['rated'], 1)
            codes = [web.post('/api/hieps', json=text).status_code for _ in range(3)]
            self.assertEqual(codes[-1], 503)
            self.assertEqual(web.get('/api/models').json()['llm'], dict(name='fake', used=6, limit=6))
            web, store = self.site(tmp, client=Fake())
            self.assertIsNone(web.post('/api/hieps', json=text).json()['id'])
            self.assertEqual(web.get('/api/analytics').json()['total'], 0)

    def test_hosted_without_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            web,_ = self.site(tmp,trained=False,client=Fake('Futbol','Spor'))
            self.assertEqual(web.post('/api/hieps',json=dict(text='Metin bir maç hakkında yazıldı.',model='hieps-interpress')).status_code,200)
            self.assertIn('interpress', web.get('/api/models').json()['hosted_datasets'])

    def test_password_and_public_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                self.site(tmp, public=True)
            web, _ = self.site(tmp, password='gizli-şifre', public=True)
            for url in ('/', '/api/models', '/static/lab.js', '/api/export.csv'):
                self.assertEqual(web.get(url).status_code, 401)
                self.assertEqual(web.get(url, auth=('x', 'wrong')).status_code, 401)
            web.headers['cf-connecting-ip'] = 'other visitor'
            right = ('any', 'gizli-şifre'.encode())
            self.assertEqual(web.get('/', auth=right).status_code, 200)
            self.assertEqual(web.get('/openapi.json', auth=right).status_code, 404)
            self.assertEqual(web.post('/api/history/clear',auth=right,json={'confirm':'clear-manual'}).status_code,403)
            self.assertTrue(web.get('/api/research', auth=right).json()['public'])
            self.assertFalse(web.get('/api/research', auth=right).json()['replay'])
            self.assertEqual(web.get('/api/research/example/interpress/1', auth=right).status_code, 404)
            self.assertEqual([web.get('/', auth=('x', 'wrong')).status_code for _ in range(21)][-1], 429)
            web.headers['cf-connecting-ip'] = 'third visitor'
            self.assertEqual(web.get('/', auth=right).status_code, 200)
