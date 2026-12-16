import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.b06_handoff import training_evidence, validate_report, write_package


class HandoffTests(unittest.TestCase):
    def test_training_evidence_pairs_best_and_stop_within_seed(self):
        histories = {(8, 1): [dict(train_loss=2, val_loss=1), dict(train_loss=1, val_loss=2)],
                     (8, 2): [dict(train_loss=1, val_loss=3), dict(train_loss=2, val_loss=4)]}
        runs = {k: dict(best_epoch=1) for k in histories}
        self.assertEqual(training_evidence(runs, histories, 8), 1)

    def test_missing_and_duplicate_figures_rejected(self):
        for text in ("", "![图 6-1](b_results/6-1_performance.png)\n"*10):
            with self.assertRaises(ValueError):
                validate_report(text)

    def test_published_report_uses_portable_figure_paths(self):
        docs = Path(__file__).resolve().parents[1] / "docs"
        text = (docs/"b_chapters_6_7.md").read_text(encoding="utf-8")
        self.assertEqual(text.count("](b_results/"), 10)
        converted = validate_report(text)
        self.assertEqual(converted.count("](figures/png/"), 10)
        self.assertNotIn("b_results/", converted)

    def test_preserves_bytes_and_does_not_package_other_files(self):
        from zipfile import ZipFile
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"kept").write_bytes(b"a\r\nb")
            (root/"private").write_bytes(b"not requested")
            target = root/"pack.zip"
            write_package(target, {"docs/kept": root/"kept"})
            with ZipFile(target) as data:
                self.assertEqual(set(data.namelist()), {"docs/kept", "SHA256SUMS.txt"})
                self.assertEqual(data.read("docs/kept"), b"a\r\nb")
