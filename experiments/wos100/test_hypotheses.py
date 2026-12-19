import unittest

from hypotheses import KEYS, ONES, ORDER, fit, folds, route, weighted


class Hypotheses(unittest.TestCase):
    def test_no_overlap(self):
        tests = []
        for train,test in folds(100):
            self.assertEqual((len(train),len(test)),(80,20))
            self.assertTrue(set(train).isdisjoint(test))
            tests.extend(test)
        self.assertEqual(sorted(tests),list(range(100)))

    def test_training_candidates(self):
        saved = {(0,k): ((0,0,-1),(2,3)) for k in KEYS}
        g,l = fit([0],[(0,2), (1,3)],saved)
        self.assertEqual(g[KEYS[0]],(.8,.8))
        self.assertEqual(l[KEYS[0]],(1,2/3))

    def test_invalid_agreement(self):
        saved = {(0,k): ((1,),(2,)) for k in ORDER}
        for policy in ('A2','A3','Progressive'):
            self.assertEqual(route(0,policy,saved,{2:0}),(KEYS,None))

    def test_progressive_majority(self):
        saved = {(0,k): ((0,),(2,)) for k in ORDER}
        saved[0,ORDER[1]] = ((1,),(3,))
        parents = {2:0,3:1}
        self.assertEqual(route(0,'Progressive',saved,parents),(ORDER[:3],(0,2)))
        self.assertEqual(route(0,'A3',saved,parents),(KEYS,None))
        # A2 must not read any later strategy on agreement.
        del saved[0,ORDER[2]]
        saved[0,ORDER[1]] = saved[0,ORDER[0]]
        self.assertEqual(route(0,'A2',saved,parents),(ORDER[:2],(0,2)))

    def test_weights(self):
        keys = KEYS[:2]
        saved = {(0,keys[0]):((0,),(2,)), (0,keys[1]):((1,),(3,))}
        parents = {2:0,3:1}
        self.assertEqual(weighted(0,keys,saved,parents,ONES),(0,2))
        w = {keys[0]:(1,.1),keys[1]:(.5,1)}
        self.assertEqual(weighted(0,keys,saved,parents,w),(1,3))
