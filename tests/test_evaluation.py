import unittest
from htc.evaluation import scores
from htc.taxonomy import Node, TaxonomyManager


class Evaluation(unittest.TestCase):
    def setUp(self):
        self.tree = TaxonomyManager({i:Node(i,str(i),p) for i,p in enumerate([(),(),(0,),(0,1)])})

    def test_abstention_and_wrong_edge(self):
        r = scores([([(0,2)],[]), ([(0,2)],[(1,2)])],self.tree)
        self.assertEqual((r['valid'],r['exact'],r['abstained']),(0,0,1))
        self.assertAlmostEqual(r['micro_f1'],1/3)
        self.assertEqual(r['example_f1'],.25)

    def test_shared_ancestors(self):
        r = scores([([(0,2),(0,3)],[(0,3),(0,2)])],self.tree)
        self.assertEqual(r['micro_f1'],1)
        self.assertEqual(r['macro_f1'],.75)
        self.assertEqual(r['exact'],1)

    def test_short_path(self):
        r = scores([([(0,)],[(0,3)])],self.tree)
        self.assertEqual(r['valid'],1)
        self.assertAlmostEqual(r['micro_f1'],2/3)
        with self.assertRaises(ValueError):
            scores([([(1,2)],[])],self.tree)
