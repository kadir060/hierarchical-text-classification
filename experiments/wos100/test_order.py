import unittest
from itertools import permutations

from order_search import choose
from hypotheses import ORDER, route


class OrderTests(unittest.TestCase):
    def test_permutations(self):
        saved = {(0,k):((x,),(x+2,)) for k,x in zip(ORDER,(0,1,1,0,0))}
        for order in permutations(ORDER):
            keys,p = route(0,'Progressive',saved,{2:0,3:1},order)
            labels = [saved[0,k][0][0] for k in order]
            n = 2 if labels[0]==labels[1] else 3
            self.assertEqual(keys,order[:n])
            x = int(sum(labels[:n])>n/2)
            self.assertEqual(p,(x,x+2))

    def test_constraints(self):
        ref = dict(order='Original',seconds=12,micro=.625,exact=.49,valid=1)
        a = dict(ref,order='a',seconds=10,micro=.62)
        b = dict(ref,order='b',seconds=1,exact=.48)
        self.assertEqual(choose([a,b],ref,0),ref)
        self.assertEqual(choose([a,b],ref,.01),a)
