import unittest
import math
import torch

from src.analysis.propagation import propagate
from src.analysis.rewiring import canonical_edges, rewire_series, graph_stats


class ControlsTest(unittest.TestCase):
    def test_irregular_normalization_and_isolate(self):
        edges = torch.tensor([[0,1,1,2], [1,0,2,1]])
        x = torch.eye(4, dtype=torch.float64)
        y = dict(propagate(x, edges, [0,1,2]))
        c = 1/math.sqrt(6)
        p = torch.tensor([[.5,c,0,0], [c,1/3,c,0], [0,c,.5,0], [0,0,0,1.]], dtype=x.dtype)
        self.assertTrue(torch.equal(y[0], torch.eye(4, dtype=x.dtype)))
        torch.testing.assert_close(y[1], p)
        torch.testing.assert_close(y[2], p @ p)

    def test_canonical_and_replay(self):
        raw = torch.tensor([[0,1,2,3,0,0], [1,0,3,2,0,1]])
        self.assertEqual(canonical_edges(raw, 5), [(0,1),(2,3)])
        edges = raw[:, :4].clone()
        saved = edges.clone()
        a = list(rewire_series(edges, 5, [0,1,5], seed=12))
        b = list(rewire_series(edges, 5, [5], seed=12))
        self.assertTrue(torch.equal(saved, edges))
        self.assertTrue(torch.equal(a[0][1], saved))
        self.assertTrue(torch.equal(a[-1][1], b[0][1]))
        stats = graph_stats(edges, a[1][1], 5)
        self.assertEqual(stats['components'], 3)
        self.assertEqual(stats['largest_component'], 2)
        self.assertEqual(stats['retention'], 0)
        self.assertTrue(stats['degree_check'])
        self.assertEqual(a[-1][0], 5)

    def test_both_pairings_and_impossible_swap(self):
        edges = torch.tensor([[0,1,2,3], [1,0,3,2]])
        choices = {tuple(canonical_edges(next(rewire_series(edges,4,[1],seed))[1],4))
                   for seed in range(20)}
        self.assertEqual(choices, {((0,2),(1,3)), ((0,3),(1,2))})
        with self.assertRaises(RuntimeError):
            list(rewire_series(torch.tensor([[0,1,1,2],[1,0,2,1]]),3,[1],seed=0))

    def test_degree_per_node_and_invalid_coo(self):
        star = torch.tensor([[0,1,0,2], [1,0,2,0]])
        changed = torch.tensor([[1,0,1,2], [0,1,2,1]])
        for bad in [changed, star[:, :3], star[:, [0,1,0,1]], star[:, [0,1,2,2]],
                    torch.tensor([[0,1,0,2], [1,0,0,0]])]:
            with self.assertRaises(ValueError):
                graph_stats(star, bad, 3)
