import unittest

from B.experiments.b01_verify_baseline import compare_history, compare_split, summarize


class BaselineAuditTest(unittest.TestCase):
    def test_replay_detects_misalignment_and_training_drift(self):
        epoch = dict(epoch=1, train_loss=1.2, val_loss=1.3,
                     val_accuracy=0.7, val_macro_f1=0.68)
        expected = [epoch, dict(epoch, epoch=2)]
        for broken in ([epoch], [epoch, epoch]):
            with self.assertRaises(ValueError):
                compare_history(broken, expected)
        report = compare_history([epoch, dict(epoch, epoch=2, train_loss=1.21)], expected)
        self.assertEqual(report["train_loss"]["failed"], 1)
        self.assertAlmostEqual(report["train_loss"]["max_abs_error"], 0.01)
        self.assertEqual(report["val_accuracy"]["failed"], 0)

    def test_absolute_tolerance_and_nonfinite(self):
        reference = dict(loss=1.2, accuracy=0.8, macro_f1=0.7)
        measured = dict(loss=1.20000011, accuracy=0.80000005, macro_f1=float("nan"))
        rows = compare_split("gcn", 1, "test", measured, reference)
        status = {row["metric"]: row["passed"] for row in rows}
        self.assertEqual(status, {"loss": False, "accuracy": True, "macro_f1": False})

    def test_missing_seed_or_duplicate_rejected(self):
        ref = dict(loss=1.0, accuracy=0.6, macro_f1=0.5)
        rows = [row for model in ("mlp", "gcn") for seed in range(1, 11)
                for split in ("val", "test")
                for row in compare_split(model, seed, split, ref, ref)]
        self.assertEqual(summarize(rows)["passed"], 120)
        for broken in (rows[:-6], rows[:-1] + [rows[0]], rows + rows[:1]):
            with self.assertRaises(ValueError):
                summarize(broken)
