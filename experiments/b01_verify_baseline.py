"""Audit released checkpoints, optionally replaying seed 1 on train/val only."""
import argparse
import csv
import hashlib
import json
import math
import platform
from collections import Counter
from pathlib import Path

from src.results import save_history, save_json, write_csv

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "results" / "cora_baseline_v1"
OUTPUT = ROOT / "artifacts" / "p0"
MODELS = ("mlp", "gcn")
SEEDS = range(1, 11)
METRICS = ("loss", "accuracy", "macro_f1")
ATOL = 1e-7


def compare_split(model, seed, split, measured, reference):
    rows = []
    for metric in METRICS:
        actual, expected = measured[metric], reference[metric]
        delta = abs(actual - expected)
        rows.append(dict(model=model, seed=seed, split=split, metric=metric,
                         expected=expected, actual=actual, abs_error=delta,
                         passed=math.isfinite(delta) and delta <= ATOL))
    return rows


def summarize(rows):
    keys = Counter((r["model"], r["seed"], r["split"], r["metric"]) for r in rows)
    expected = Counter((m, s, p, k) for m in MODELS for s in SEEDS
                       for p in ("val", "test") for k in METRICS)
    if keys != expected:
        raise ValueError("Incomplete or duplicated baseline measurements")
    summary = {"passed": sum(r["passed"] for r in rows), "count": len(rows), "atol": ATOL}
    for m in METRICS:
        errors = [r["abs_error"] for r in rows if r["metric"] == m]
        summary[m] = {"max_abs_error": max(errors) if all(map(math.isfinite, errors)) else None,
                      "failed": sum(not e <= ATOL for e in errors)}
    return summary


def compare_history(actual, expected):
    """Detect missing epochs before comparing all four logged float fields."""
    if not expected or len(actual) != len(expected):
        raise ValueError("Different history lengths")
    for i, (a, b) in enumerate(zip(actual, expected), start=1):
        if int(a["epoch"]) != i or int(b["epoch"]) != i:
            raise ValueError(f"Misaligned epoch {i}")
    result = {}
    for key in ("train_loss", "val_loss", "val_accuracy", "val_macro_f1"):
        errors = [abs(a[key] - float(b[key])) for a, b in zip(actual, expected)]
        result[key] = dict(max_abs_error=max(errors) if all(map(math.isfinite, errors)) else None,
                           failed=sum(not e <= ATOL for e in errors))
    return result


def replay_seed_one(data):
    from src.runner import RunConfig, train_model

    reports = {}
    for name in MODELS:
        folder = REFERENCE / name / "seed_01"
        record = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        with (folder / "history.csv").open(encoding="utf-8", newline="") as f:
            history = list(csv.DictReader(f))
        result = train_model(name, data, RunConfig(**record["config"]), seed=1, device="cpu")
        save_history(OUTPUT / f"{name}_seed01_local.csv", result.history)
        report = dict(best_epoch=result.best_epoch, stopped_epoch=result.stopped_epoch,
                      expected_best=record["best_epoch"], expected_stop=record["stopped_epoch"])
        try:
            report["metrics"] = compare_history(result.history, history)
            report["passed"] = (result.best_epoch == record["best_epoch"]
                                and result.stopped_epoch == record["stopped_epoch"]
                                and all(r["failed"] == 0 for r in report["metrics"].values()))
        except ValueError as exc:
            report.update(passed=False, error=str(exc))
        reports[name] = report
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="Also audit both seed-1 histories")
    args = parser.parse_args()
    import torch
    import torch_geometric
    from src.data import inspect_masks, load_cora
    from src.runner import evaluate, load_best_model

    data = load_cora()
    counts = inspect_masks(data)
    if (counts != dict(train=140, val=500, test=1000, unused=1068)
            or tuple(data.x.shape) != (2708, 1433) or tuple(data.edge_index.shape) != (2, 10556)
            or data.y.unique().tolist() != list(range(7))):
        raise ValueError("Unexpected Cora graph or public split")
    rows, hashes = [], {}
    for name in MODELS:
        for seed in SEEDS:
            folder = REFERENCE / name / f"seed_{seed:02d}"
            record = json.loads((folder / "run.json").read_text(encoding="utf-8"))
            path = folder / "best.pt"
            model, meta = load_best_model(path, device="cpu", freeze=True)
            if (record["seed"] != seed or record["model"] != name or meta["model_name"] != name
                    or record["config"] != meta["run_config"]
                    or record["best_epoch"] != meta["best_epoch"]
                    or record["best_val_metrics"] != meta["best_val_metrics"]
                    or sum(p.numel() for p in model.parameters()) != record["parameter_count"]):
                raise ValueError(f"Checkpoint metadata mismatch at {folder}")
            hashes[path.relative_to(REFERENCE).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
            for split, mask, key in (("val", data.val_mask, "best_val_metrics"),
                                     ("test", data.test_mask, "final_test_metrics")):
                rows.extend(compare_split(name, seed, split,
                                          evaluate(model, data, mask=mask), record[key]))
    summary = summarize(rows)
    summary.update(python=platform.python_version(), torch=torch.__version__,
                   pyg=torch_geometric.__version__, device="cpu", threads=torch.get_num_threads(),
                   split_counts=counts)
    write_csv(OUTPUT / "inference.csv", rows)
    replay = replay_seed_one(data) if args.replay else {}
    summary["seed_1_replay"] = replay
    print(json.dumps(summary, indent=2))
    save_json(OUTPUT / "audit.json", {**summary, "checkpoint_sha256": hashes})
    if summary["passed"] != len(rows) or any(not r["passed"] for r in replay.values()):
        raise SystemExit("Strict audit failed. See artifacts/p0/audit.json and inference.csv.")


if __name__ == "__main__":
    main()
