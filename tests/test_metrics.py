import unittest

import torch

from src.metrics import compute_metrics


class MetricsTest(unittest.TestCase):
    def test_hand_computed_case(self) -> None:
        logits = torch.tensor(
            [
                [3.0, 1.0, 0.0],
                [0.0, 1.0, 3.0],
                [0.0, 1.0, 4.0],
                [0.0, 4.0, 1.0],
            ]
        )
        targets = torch.tensor([0, 1, 2, 2])
        metrics = compute_metrics(logits, targets, num_classes=3)
        self.assertAlmostEqual(metrics["accuracy"], 0.5)
        self.assertAlmostEqual(metrics["macro_f1"], 0.5)

    def test_perfect_prediction(self) -> None:
        logits = torch.tensor([[3.0, 1.0], [0.0, 2.0]])
        targets = logits.argmax(dim=1)
        self.assertEqual(
            compute_metrics(logits, targets, num_classes=2),
            {"accuracy": 1.0, "macro_f1": 1.0},
        )

    def test_invalid_shapes_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            compute_metrics(
                torch.zeros(2, 3),
                torch.zeros(3, dtype=torch.long),
                num_classes=3,
            )


if __name__ == "__main__":
    unittest.main()
