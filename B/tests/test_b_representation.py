import unittest
import torch

from B.analysis.representation import representation_stats
from B.experiments.oversmoothing.b02_oversmoothing import check_history


class RepresentationTests(unittest.TestCase):
    edges = torch.tensor([[0, 1, 1, 2, 1], [1, 0, 2, 1, 1]])

    def test_constant_and_zero(self):
        stats = representation_stats(torch.ones(3, 2), self.edges)
        self.assertEqual(stats["representation_spread"], 0)
        self.assertAlmostEqual(stats["edge_cosine_similarity"], 1)
        self.assertEqual(stats["valid_edges"], 2)
        zeros = representation_stats(torch.zeros(3, 2), self.edges)
        self.assertIsNone(zeros["edge_cosine_similarity"])
        self.assertEqual(zeros["zero_fraction"], 1)
        self.assertIsNone(zeros["normalized_spread"])

    def test_scaling_invalid_edges_and_spread(self):
        h = torch.tensor([[1., 0.], [0., 1.], [0., 0.]])
        for scale in (1, 7):
            stats = representation_stats(h * scale, self.edges)
            self.assertAlmostEqual(stats["representation_spread"], scale**2 * 4/9)
            self.assertAlmostEqual(stats["normalized_spread"], 2/3)
            self.assertEqual(stats["edge_cosine_similarity"], 0)
            self.assertEqual(stats["valid_edges"], 1)
        with self.assertRaises(ValueError):
            representation_stats(h * float("nan"), self.edges)

    def test_selection_and_patience(self):
        rows = [dict(epoch=i, val_macro_f1=f, val_accuracy=a, train_loss=1., val_loss=1.)
                for i, (f,a) in enumerate([(0.7,0.4),(0.7,0.6),(0.7,0.6),(0.6,1.)], 1)]
        check_history(rows, 2, 4, 200, 2)
        for best, stop in ((3,4), (2,3), (1,4)):
            with self.assertRaises(ValueError):
                check_history(rows[:stop], best, stop, 200, 2)
