import unittest

from B.experiments.b05_analyze_results import index, check_pairs, depth_contrast, hidden_profile, run_key


class AnalysisTests(unittest.TestCase):
    def test_single_run_requires_input_hidden_and_output_rows(self):
        from B.experiments.b05_analyze_results import run_layers
        rows = [dict(layer=str(i)) for i in range(3)]
        self.assertEqual(run_layers(rows, 2), rows)
        for bad in (rows[:-1], rows + rows[-1:], rows[:2] + rows[:1]):
            with self.assertRaises(ValueError):
                run_layers(bad, 2)

    def test_render_names_and_chapter_order(self):
        from B.experiments.b05_figures import PAGES
        keys = [key.split("_")[0] for key in PAGES]
        self.assertEqual(keys, ["6-1", "6-2", "6-3", "6-4", "6-5", "T6",
                                "7-1", "7-2", "7-3", "7-4", "7-5", "T7"])

    def test_reject_incomplete_or_repeated_training_matrix(self):
        rows = [dict(seed=i) for i in (1, 2)]
        for bad in [rows[:1], rows + rows[:1], rows[:1]*2, rows + [dict(seed=3)]]:
            with self.assertRaises(ValueError):
                index(bad, lambda r: r["seed"], [1, 2])

    def test_original_is_not_a_rewiring_seed(self):
        row = dict(successful_swaps="0", rewire_seed="", train_seed="2")
        self.assertEqual(run_key(row), (0, 0, 2))
        with self.assertRaises(ValueError):
            run_key(dict(row, rewire_seed="1001"))

    def test_detect_mispaired_gain_and_nonfinite_delta(self):
        ref = {"test_accuracy": .7, "test_macro_f1": .6}
        mlp = {"test_accuracy": .5, "test_macro_f1": .4}
        row = dict(test_accuracy=.45, test_macro_f1=.35, gain_test_accuracy=-.05,
                   gain_test_macro_f1=-.05, delta_test_accuracy=-.25, delta_test_macro_f1=-.25)
        check_pairs(row, ref, mlp)
        for bad in (dict(row, gain_test_accuracy=.05), dict(row, delta_test_macro_f1=float('nan'))):
            with self.assertRaises(ValueError):
                check_pairs(bad, ref, mlp)

    def test_depth_comparison_uses_matching_seeds(self):
        runs = {(2, 1): {"test_accuracy": .75}, (2, 2): {"test_accuracy": .9},
                (8, 2): {"test_accuracy": .8}, (8, 1): {"test_accuracy": .7}}
        delta = depth_contrast(runs, 8, [1, 2])
        self.assertAlmostEqual(delta[0], -5)
        self.assertAlmostEqual(delta[1], -10)

    def test_hidden_profile_omits_input_and_logits(self):
        layers = {(2, seed, layer): {"x": value} for seed in (1, 2)
                  for layer, value in enumerate([10, seed, 40])}
        self.assertEqual(hidden_profile(layers, 2, "x", [1, 2]), [1.5])
