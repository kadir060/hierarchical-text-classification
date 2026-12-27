import unittest
from types import SimpleNamespace
from htc.app.live import Progressive, ORDERS
from htc.methods.hieps import STRATEGIES


class EarlyExit(unittest.TestCase):
    def predict(self,paths):
        calls=[]
        class Agent:
            def run(self,key,ask,lang):
                ask('prompt')
                return {'paths':paths.get(key,[])}, [[]]
        tree=SimpleNamespace(get_max_depth=lambda:1)
        model=SimpleNamespace(engine=Agent(),tree=tree)
        item=SimpleNamespace(id='test',text='sample',language='en')
        order=ORDERS['AP tuned']
        def backend(uid,key,text):
            return lambda _: calls.append(key)
        row=Progressive(model,order).predict(item,backend)
        return calls,row

    def test_stops_before_third_request(self):
        order=ORDERS['AP tuned']
        calls,row=self.predict({k:[[7]] for k in order[:2]})
        self.assertEqual(calls,list(order[:2]))
        self.assertEqual(row['path_valid'],(7,))

    def test_ambiguous_does_not_vote(self):
        a,b,c,*_=ORDERS['AP tuned']
        calls,row=self.predict({a:[[1],[2]],b:[[1]],c:[[1]]})
        self.assertEqual(calls,[a,b,c])

    def test_fallback_no_duplicates(self):
        calls,row=self.predict({})
        self.assertCountEqual(calls,STRATEGIES)
        self.assertFalse(row['path_valid'])
