import unittest
from htc.taxonomy import Node, TaxonomyManager


class TaxonomyTest(unittest.TestCase):
    def setUp(self):
        nodes = [Node(1, "root", ()), Node(2, "other", ()), Node(3, "branch", (1,)),
                 Node(4, "shared", (3, 2)), Node(5, "leaf", (1,))]
        self.tax = TaxonomyManager({n.id: n for n in nodes}, {1: [5, 3]})

    def test_mixed_depth(self):
        t = self.tax
        self.assertEqual(t.get_max_depth(), 3)
        self.assertEqual(t.get_labels_by_level(2), (3, 4, 5))
        self.assertEqual(t.get_labels_by_level(3), (4,))
        self.assertEqual(list(t.get_paths(4)), [(1, 3, 4), (2, 4)])
        self.assertEqual(t.get_ancestors(4), (1, 2, 3))
        self.assertEqual(t.get_roots(), (1, 2))
        self.assertEqual(t.get_leaves(), (4, 5))

    def test_traversals(self):
        self.assertEqual(self.tax.to_bfs(), (1, 2, 5, 3, 4))
        self.assertEqual(self.tax.to_dfs(), (1, 5, 3, 4, 2))

    def test_paths(self):
        self.assertTrue(self.tax.is_valid_path([1, 3]))
        for path in ([], [3, 4], [1, 4], [1, 42], [True]):
            self.assertFalse(self.tax.is_valid_path(path))

    def test_invalid_structure(self):
        with self.assertRaisesRegex(ValueError, "child order"):
            TaxonomyManager(self.tax.nodes, {1: [3]})
        with self.assertRaisesRegex(ValueError, "Unknown parent"):
            TaxonomyManager({1: Node(1, "bad", (2,))})
