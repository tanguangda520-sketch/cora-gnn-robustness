import unittest

import torch
from torch_geometric.data import Data

from C.analysis.perturbations import mask_features, perturb_edges
from C.experiments.c01_robustness import summarize
from src.models.mlp import MLP
from src.runner import evaluate


def undirected_pairs(edge_index):
    return {
        (min(int(source), int(target)), max(int(source), int(target)))
        for source, target in edge_index.T.tolist()
        if source != target
    }


class PerturbationTest(unittest.TestCase):
    def setUp(self):
        # Four undirected edges forming a cycle.
        self.edges = torch.tensor(
            [[0, 1, 1, 2, 2, 3, 3, 0], [1, 0, 2, 1, 3, 2, 0, 3]]
        )

    def test_edge_drop_is_paired_deterministic_and_non_destructive(self):
        original = self.edges.clone()
        dropped = perturb_edges(self.edges, 4, 0.5, 7, "drop")
        original_pairs = undirected_pairs(self.edges)
        dropped_pairs = undirected_pairs(dropped)
        self.assertEqual(len(dropped_pairs), 2)
        self.assertEqual(len(original_pairs - dropped_pairs), 2)
        self.assertTrue(dropped_pairs < original_pairs)
        self.assertEqual(dropped.shape, (2, 4))
        self.assertFalse(bool((dropped[0] == dropped[1]).any()))
        self.assertTrue(torch.equal(dropped, perturb_edges(self.edges, 4, 0.5, 7, "drop")))
        self.assertTrue(torch.equal(self.edges, original))

    def test_edge_add_excludes_existing_edges_and_self_loops(self):
        path = torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]])
        original = path.clone()
        added = perturb_edges(path, 4, 1 / 3, 11, "add")
        original_pairs = undirected_pairs(path)
        added_pairs = undirected_pairs(added)
        self.assertEqual(len(added_pairs), 4)
        self.assertEqual(len(added_pairs - original_pairs), 1)
        self.assertTrue(original_pairs < added_pairs)
        self.assertEqual(added.shape[1], 8)
        self.assertFalse(bool((added[0] == added[1]).any()))
        self.assertTrue(torch.equal(added, perturb_edges(path, 4, 1 / 3, 11, "add")))
        self.assertTrue(torch.equal(path, original))

    def test_add_rejects_more_edges_than_available(self):
        triangle = torch.tensor([[0, 0, 1, 1, 2, 2], [1, 2, 0, 2, 0, 1]])
        with self.assertRaises(ValueError):
            perturb_edges(triangle, 3, 0.5, 5, "add")

    def test_feature_mask_is_deterministic_and_non_destructive(self):
        x = torch.tensor([[1.0, 0.0, 2.0], [3.0, 4.0, 5.0]])
        original = x.clone()
        masked = mask_features(x, 0.5, 19)
        self.assertTrue(torch.equal(masked, mask_features(x, 0.5, 19)))
        self.assertTrue(torch.all((masked == 0) | (masked == x)))
        self.assertTrue(torch.equal(x, original))
        self.assertTrue(torch.equal(mask_features(x, 0, 19), x))
        self.assertEqual(int(mask_features(x, 1, 19).abs().sum()), 0)

    def test_invalid_arguments_are_rejected(self):
        x = torch.ones(2, 2)
        for rate in (-0.1, 1.1):
            with self.assertRaises(ValueError):
                perturb_edges(self.edges, 4, rate, 1, "drop")
            with self.assertRaises(ValueError):
                mask_features(x, rate, 1)
        with self.assertRaises(ValueError):
            perturb_edges(self.edges, 4, 0.1, 1, "replace")

    def test_mlp_metrics_ignore_edge_only_perturbations(self):
        data = Data(
            x=torch.randn(4, 3),
            edge_index=self.edges,
            y=torch.tensor([0, 1, 0, 1]),
        )
        model = MLP(in_dim=3, hidden_dim=4, out_dim=2, dropout=0.0).eval()
        mask = torch.ones(4, dtype=torch.bool)
        clean = evaluate(model, data, mask)
        changed_edges = perturb_edges(self.edges, 4, 0.5, 23, "drop")
        perturbed = evaluate(model, data, mask, edge_index=changed_edges)
        self.assertEqual(perturbed, clean)


class SummaryTest(unittest.TestCase):
    def test_summary_keeps_paired_deltas_and_sample_std(self):
        rows = [
            {
                "model": "mlp", "perturbation": "feature_mask", "rate": 0.2,
                "accuracy": 0.5, "macro_f1": 0.4,
                "accuracy_delta": -0.1, "macro_f1_delta": -0.2,
            },
            {
                "model": "mlp", "perturbation": "feature_mask", "rate": 0.2,
                "accuracy": 0.7, "macro_f1": 0.6,
                "accuracy_delta": -0.2, "macro_f1_delta": -0.1,
            },
        ]
        record = summarize(rows)[0]
        self.assertEqual(record["n"], 2)
        self.assertAlmostEqual(record["accuracy_mean"], 0.6)
        self.assertAlmostEqual(record["accuracy_delta_mean"], -0.15)
        self.assertAlmostEqual(record["accuracy_delta_std"], 2 ** -0.5 / 10)
        self.assertAlmostEqual(record["macro_f1_delta_std"], 2 ** -0.5 / 10)


if __name__ == "__main__":
    unittest.main()
