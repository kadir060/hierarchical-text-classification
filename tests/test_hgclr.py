import importlib.util
import unittest

from htc.taxonomy import Node, TaxonomyManager

TREE = TaxonomyManager({0: Node(0, 'spor', ()), 5: Node(5, 'futbol', (0,)), 2: Node(2, 'basketbol', (0,)),
                        7: Node(7, 'ekonomi', ()), 9: Node(9, 'altın', (7,))})


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('transformers'),
                     'Install the hgclr extra')
class HGCLRTest(unittest.TestCase):
    def model(self, **options):
        import torch
        from transformers import BertConfig, BertModel
        from htc.methods.hgclr.model import HGCLR
        torch.manual_seed(0)
        config = BertConfig(vocab_size=50, hidden_size=48, num_hidden_layers=2, num_attention_heads=4,
                            intermediate_size=192, max_position_embeddings=32)
        names = torch.tensor([[1, 2], [3, 0], [4, 0], [5, 6], [7, 0]])
        return HGCLR(BertModel(config, add_pooling_layer=False), TREE, names, (names > 0).long(), **options)

    def test_structure(self):
        import torch
        model = self.model()
        self.assertEqual(model.distance.tolist(), [[0, 1, 1, 2, 3], [1, 0, 2, 3, 4], [1, 2, 0, 3, 4],
                                                   [2, 3, 3, 0, 1], [3, 4, 4, 1, 0]])
        with torch.no_grad():
            model.edge.copy_(torch.tensor([1., 2., 3., 4., 5.]))
        bias = model.edge_bias()
        self.assertAlmostEqual(bias[1, 2].item(), 2.5)            # futbol-spor-basketbol: (2 + 3) / 2
        self.assertAlmostEqual(bias[1, 4].item(), 3.0)            # through the virtual root: 12 / 4
        self.assertEqual(bias.diagonal().tolist(), [0] * 5)

    def test_graph_layer_starts_as_bert(self):
        import torch
        model = self.model(graph='bert').eval()
        x = torch.randn(5, 48)
        expected = model.encoder.encoder.layer[0](x[None])[0][0]
        actual = model.graph(x, model.distance, model.edge_bias())
        self.assertTrue(torch.allclose(expected, actual, atol=1e-5))

    def test_every_part_learns(self):
        import torch
        for graph in ('bert', 'graphormer'):
            model = self.model(graph=graph)
            ids = torch.randint(1, 50, (4, 10))
            targets = torch.tensor([[1., 1, 0, 0, 0], [1, 0, 1, 0, 0], [0, 0, 0, 1, 1], [0, 0, 0, 1, 0]])
            loss, parts = model(ids, torch.ones_like(ids), targets)
            loss.backward()
            self.assertEqual([n for n, p in model.named_parameters()
                              if p.grad is None or (p.grad == 0).all()
                              and 'position' not in n and 'token_type' not in n], [])
            self.assertTrue(0 < parts['kept'] <= 1)

    def test_starts_at_training_frequencies(self):
        import torch
        model = self.model()
        model.start_at_frequencies(torch.tensor([50., 25, 0, 99, 1]), 99)
        expected = torch.tensor([.505, .255, .005, .995, .015])
        self.assertTrue(torch.allclose(model.classifier.bias.sigmoid(), expected, atol=1e-5))

    def test_selection_keeps_or_zeroes(self):
        import torch
        model = self.model(gamma=0.3 * 5 / 141)
        embeddings = torch.randn(2, 9, 48)
        sample, kept = model.positive(embeddings, torch.ones(2, 9), torch.tensor([[1., 1, 0, 0, 0], [0, 0, 0, 1, 1]]))
        same = torch.isclose(sample, embeddings).all(-1)
        self.assertTrue((same | (sample == 0).all(-1)).all())
        self.assertAlmostEqual(kept.item(), same.float().mean().item(), places=5)

    def test_paths(self):
        from htc.methods.hgclr.__main__ import to_paths
        self.assertEqual(to_paths([5, 0, 7], TREE), [(0, 5), (7,)])
        self.assertEqual(to_paths([5], TREE), [(5,)])
        self.assertFalse(TREE.is_valid_path((5,)))
        self.assertEqual(to_paths([], TREE), [])
