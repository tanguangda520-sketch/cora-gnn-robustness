import unittest
from itertools import product

import torch

from B.experiments.heterophily.b04_heterophily import check_matrix, data_id
from B.experiments.heterophily.b04_audit import homophily, aggregate, pair


class HeterophilyTests(unittest.TestCase):
    def test_depth_protocol_includes_labels(self):
        from torch_geometric.data import Data
        from B.experiments.oversmoothing.b02_oversmoothing import protocol
        data = Data(x=torch.ones(3, 2), edge_index=torch.tensor([[0, 1], [1, 0]]),
                    y=torch.tensor([0, 1, 1]))
        for key, mask in zip(("train_mask", "val_mask", "test_mask"), torch.eye(3, dtype=torch.bool)):
            data[key] = mask
        old = protocol(data)["inputs"]
        data.y[1] = 0
        self.assertNotEqual(old, protocol(data)["inputs"])

    def test_run_metadata_has_a_code_version_outside_git(self):
        from unittest.mock import patch
        from B.experiments.oversmoothing.b02_oversmoothing import run_version
        with patch("B.experiments.oversmoothing.b02_oversmoothing.code_version", side_effect=FileNotFoundError):
            self.assertEqual(run_version(), "working-tree-no-commit")
        self.assertTrue(run_version())

    def test_homophily_uses_degree_weighted_proportions(self):
        # Path 0-1-2-3, endpoint proportions 5/6 and 1/6.
        e = torch.tensor([[0,1,1,2,2,3], [1,0,2,1,3,2]])
        stats = homophily(e, torch.tensor([0,0,0,1]))
        self.assertAlmostEqual(stats["edge_homophily"], 2/3)
        self.assertAlmostEqual(stats["random_mixing"], 26/36)
        self.assertAlmostEqual(stats["adjusted_homophily"], -0.2)
        with self.assertRaises(ValueError):
            homophily(e, torch.zeros(4, dtype=torch.long))

    def test_reject_duplicate_or_missing_cells(self):
        matrix = list(product([1001,1002,1003], [1320,2639,5278], range(1,11)))
        check_matrix(matrix)
        for bad in [matrix[:-1], matrix[:-1]+[matrix[0]], matrix+[(0,0,1)]]:
            with self.assertRaises(ValueError):
                check_matrix(bad)

    def test_label_hash(self):
        data = {k: torch.ones(3) for k in
                ["x", "edge_index", "train_mask", "val_mask", "test_mask", "y"]}
        ref = data_id(data)
        data["y"][0] = 2
        self.assertNotEqual(ref, data_id(data))

    def test_graph_and_seed_variability_are_distinct(self):
        rows = [dict(rewire_seed=g, train_seed=s, value=10*g+s)
                for g in (1,2,3) for s in (1,2,3)]
        a = aggregate(rows, ["value"])
        self.assertEqual(a["value_mean"], 22)
        self.assertEqual(a["value_graph_std"], 10)
        self.assertEqual(a["value_seed_std"], 1)
        single = aggregate(rows[:3], ["value"])
        self.assertIsNone(single["value_graph_std"])
        self.assertEqual(single["value_seed_std"], 1)
        with self.assertRaises(ValueError):
            aggregate(rows[:-1], ["value"])
        with self.assertRaises(ValueError):
            aggregate(rows[:-1] + [rows[0]], ["value"])

    def test_gain_and_delta_match_training_seed(self):
        def record(seed, score):
            values = dict(loss=1, accuracy=score, macro_f1=score/2)
            return dict(seed=seed, best_epoch=1, stopped_epoch=51, parameter_count=3,
                        best_val_metrics=values, final_test_metrics=values)

        refs = {("mlp", 1): record(1, 0.1), ("gcn", 1): record(1, 0.2),
                ("mlp", 2): record(2, 0.5), ("gcn", 2): record(2, 0.8)}
        result = pair(record(2, 0.6), refs)
        self.assertAlmostEqual(result["gain_test_accuracy"], 0.1)
        self.assertAlmostEqual(result["delta_val_macro_f1"], -0.1)
        with self.assertRaises(ValueError):
            pair(record(2, float("nan")), refs)
