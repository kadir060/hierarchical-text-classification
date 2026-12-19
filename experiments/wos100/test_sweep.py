import unittest
from sweep import votes,metrics

class VotingTests(unittest.TestCase):
    def test_missing_parent(self):
        self.assertEqual(votes([[-1],[2]],{2:1})[1],(-1,-1))

    def test_tie(self):
        self.assertEqual(votes([[1,0],[2,3]],{2:0,3:1}),((1,2),(1,3)))

    def test_partial(self):
        self.assertEqual(votes([[1],[-1]],{2:1})[1],(1,-1))
        score=metrics([(1,-1)],[(1,2)],{2:1})
        self.assertEqual(score['micro'],2/3)
        self.assertEqual(score['valid'],0)
