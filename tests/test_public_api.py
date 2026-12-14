import tempfile
import unittest
from pathlib import Path

import torch

from src.data import load_cora
from src.runner import (
    RunConfig,
    TrainingResult,
    evaluate,
    forward_model,
    freeze_model,
    get_representations,
    load_best_model,
    save_checkpoint,
    train_model,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class PublicApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = load_cora()
        cls.results: dict[str, TrainingResult] = {}
        config = RunConfig(max_epochs=3, patience=3)
        for model_name in ("mlp", "gcn"):
            cls.results[model_name] = train_model(
                model_name=model_name,
                data=cls.data,
                config=config,
                seed=1,
                device="cpu",
            )

    def test_best_validation_state_is_restored(self) -> None:
        for model_name, result in self.results.items():
            with self.subTest(model=model_name):
                self.assertEqual(len(result.history), 3)
                self.assertLessEqual(result.best_epoch, result.stopped_epoch)
                self.assertFalse(result.model.training)
                metrics = evaluate(result.model, self.data, self.data.val_mask)
                for metric in ("loss", "accuracy", "macro_f1"):
                    self.assertAlmostEqual(
                        metrics[metric],
                        result.best_val_metrics[metric],
                        places=7,
                    )
                history_row = result.history[result.best_epoch - 1]
                self.assertAlmostEqual(
                    history_row["val_accuracy"], metrics["accuracy"], places=7
                )
                self.assertAlmostEqual(
                    history_row["val_macro_f1"], metrics["macro_f1"], places=7
                )

    def test_representations_have_expected_shapes(self) -> None:
        for model_name, result in self.results.items():
            with self.subTest(model=model_name):
                logits, representations = get_representations(
                    result.model, self.data
                )
                self.assertEqual(logits.shape, (self.data.num_nodes, 7))
                self.assertEqual(len(representations), 2)
                self.assertEqual(
                    representations[0].shape,
                    (self.data.num_nodes, 64),
                )
                self.assertTrue(torch.equal(logits, representations[-1]))

    def test_new_inputs_do_not_mutate_clean_graph(self) -> None:
        original_x = self.data.x.clone()
        original_edge_index = self.data.edge_index.clone()
        new_x = self.data.x.clone()
        new_x[0] = 0
        new_edge_index = self.data.edge_index.clone()

        for model_name, result in self.results.items():
            with self.subTest(model=model_name):
                evaluate(
                    result.model,
                    self.data,
                    mask=self.data.val_mask,
                    x=new_x,
                    edge_index=new_edge_index,
                )
                self.assertTrue(torch.equal(self.data.x, original_x))
                self.assertTrue(
                    torch.equal(self.data.edge_index, original_edge_index)
                )

    def test_graph_input_changes_gcn_but_not_mlp(self) -> None:
        empty_edges = torch.empty(2, 0, dtype=torch.long)
        for model_name, result in self.results.items():
            with self.subTest(model=model_name):
                result.model.eval()
                with torch.no_grad():
                    clean = forward_model(
                        result.model, self.data.x, self.data.edge_index
                    )
                    changed = forward_model(result.model, self.data.x, empty_edges)
                if model_name == "gcn":
                    self.assertFalse(torch.allclose(clean, changed))
                else:
                    self.assertTrue(torch.equal(clean, changed))

    def test_checkpoint_roundtrip_and_freeze(self) -> None:
        results_dir = PROJECT_ROOT / "results"
        results_dir.mkdir(exist_ok=True)
        for model_name, result in self.results.items():
            with self.subTest(model=model_name):
                with tempfile.TemporaryDirectory(
                    prefix="api_test_", dir=results_dir
                ) as temp_dir:
                    checkpoint_path = Path(temp_dir) / "best.pt"
                    save_checkpoint(
                        checkpoint_path,
                        result,
                        in_dim=self.data.num_node_features,
                        out_dim=7,
                    )
                    loaded, metadata = load_best_model(checkpoint_path)
                    self.assertEqual(metadata["best_epoch"], result.best_epoch)
                    self.assertFalse(loaded.training)
                    self.assertTrue(
                        all(not p.requires_grad for p in loaded.parameters())
                    )
                    expected = evaluate(
                        result.model, self.data, self.data.val_mask
                    )
                    actual = evaluate(loaded, self.data, self.data.val_mask)
                    self.assertEqual(actual, expected)

        model = freeze_model(self.results["gcn"].model)
        self.assertFalse(model.training)
        self.assertTrue(all(not p.requires_grad for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
