"""Evaluate frozen Cora baselines under random input perturbations."""

import argparse
from collections import defaultdict
import math
from pathlib import Path

import torch

from C.analysis.perturbations import mask_features, perturb_edges
from src.data import load_cora
from src.results import save_json, write_csv
from src.runner import evaluate, load_best_model

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "C/results/robustness"
BASE = ROOT / "results/cora_baseline_v1"
RATES = (0.0, 0.05, 0.10, 0.20)
PERTURB_SEEDS = (1001, 1002, 1003)


def summarize(rows):
    """Aggregate paired metrics by model, perturbation and rate."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["model"], row["perturbation"], row["rate"])].append(row)

    summary = []
    for (model_name, kind, rate), group in sorted(grouped.items()):
        record = {
            "model": model_name,
            "perturbation": kind,
            "rate": rate,
            "n": len(group),
        }
        for metric in ("accuracy", "macro_f1", "accuracy_delta", "macro_f1_delta"):
            values = [float(row[metric]) for row in group]
            mean = sum(values) / len(values)
            sd = (
                math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1))
                if len(values) > 1
                else 0.0
            )
            record[f"{metric}_mean"] = mean
            record[f"{metric}_std"] = sd
        summary.append(record)
    return summary


def run(
    output_dir=OUT,
    checkpoint_dir=BASE,
    train_seeds=range(1, 11),
    perturb_seeds=PERTURB_SEEDS,
):
    output_dir = Path(output_dir)
    checkpoint_dir = Path(checkpoint_dir)
    train_seeds = tuple(train_seeds)
    perturb_seeds = tuple(perturb_seeds)
    save_json(
        output_dir / "config.json",
        {
            "experiment": "c_random_perturbation_robustness",
            "dataset": "Cora (Planetoid public split)",
            "baseline_release": "v0.1.0",
            "rates": list(RATES),
            "train_seeds": list(train_seeds),
            "perturb_seeds": list(perturb_seeds),
            "models": ["mlp", "gcn"],
            "input_scope": "all nodes; metrics on test_mask",
            "evaluation": "frozen baseline checkpoints; deltas paired to clean model input",
        },
    )

    data = load_cora()
    original_x, original_edges = data.x.clone(), data.edge_index.clone()
    rows = []
    for model_name in ("mlp", "gcn"):
        for train_seed in train_seeds:
            checkpoint = checkpoint_dir / model_name / f"seed_{train_seed:02d}" / "best.pt"
            if not checkpoint.exists():
                raise FileNotFoundError(f"Missing baseline checkpoint: {checkpoint}")
            model, metadata = load_best_model(checkpoint, device="cpu", freeze=True)
            if any(parameter.requires_grad for parameter in model.parameters()):
                raise RuntimeError("Checkpoint model was not frozen")
            clean = evaluate(model, data, data.test_mask)
            conditions = [("clean", 0.0, 0)]
            conditions += [
                (kind, rate, perturb_seed)
                for kind in ("edge_drop", "edge_add", "feature_mask")
                for rate in RATES[1:]
                for perturb_seed in perturb_seeds
            ]
            for kind, rate, perturb_seed in conditions:
                x, edges = data.x, data.edge_index
                if kind == "edge_drop":
                    edges = perturb_edges(data.edge_index, data.num_nodes, rate, perturb_seed, "drop")
                elif kind == "edge_add":
                    edges = perturb_edges(data.edge_index, data.num_nodes, rate, perturb_seed, "add")
                elif kind == "feature_mask":
                    x = mask_features(data.x, rate, perturb_seed)
                metrics = (
                    clean
                    if kind == "clean"
                    else evaluate(model, data, data.test_mask, x=x, edge_index=edges)
                )
                rows.append(
                    {
                        "model": model_name,
                        "train_seed": train_seed,
                        "perturb_seed": perturb_seed if kind != "clean" else "",
                        "perturbation": kind,
                        "rate": rate,
                        "best_epoch": metadata["best_epoch"],
                        "clean_accuracy": clean["accuracy"],
                        "clean_macro_f1": clean["macro_f1"],
                        "accuracy": metrics["accuracy"],
                        "macro_f1": metrics["macro_f1"],
                        "accuracy_delta": metrics["accuracy"] - clean["accuracy"],
                        "macro_f1_delta": metrics["macro_f1"] - clean["macro_f1"],
                    }
                )

    if not torch.equal(data.x, original_x) or not torch.equal(data.edge_index, original_edges):
        raise RuntimeError("Perturbation modified the original Cora Data")
    write_csv(output_dir / "runs.csv", rows)
    write_csv(output_dir / "summary.csv", summarize(rows))
    print(f"Saved {len(rows)} rows to {output_dir / 'runs.csv'}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(OUT))
    parser.add_argument("--checkpoint-dir", default=str(BASE))
    parser.add_argument("--train-seeds", type=int, nargs="+", default=list(range(1, 11)))
    parser.add_argument("--perturb-seeds", type=int, nargs="+", default=list(PERTURB_SEEDS))
    args = parser.parse_args()
    run(
        output_dir=args.output_dir,
        checkpoint_dir=args.checkpoint_dir,
        train_seeds=args.train_seeds,
        perturb_seeds=args.perturb_seeds,
    )


if __name__ == "__main__":
    main()
