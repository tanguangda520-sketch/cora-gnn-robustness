"""Run --smoke first, then --formal. Completed run folders are immutable."""
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch_geometric

from B import B_ROOT, ROOT
from experiments.a04_run_baselines import code_version
from B.analysis.representation import representation_stats
from src.data import load_cora, inspect_masks
from src.results import save_history, save_json, write_csv, source_fingerprints
from src.runner import RunConfig, evaluate, get_representations, load_best_model, save_checkpoint, train_model

BASE = ROOT / "results/cora_baseline_v1"
OUT = B_ROOT / "results/oversmoothing"
SMOKE = B_ROOT / "artifacts/depth/validation.json"
CONFIG = "B/configs/b_oversmoothing.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_version():
    try:
        return code_version()
    except FileNotFoundError:  # Git may be absent in the portable archive.
        return "working-tree-no-commit"


def data_id(data):
    return {k: hashlib.sha256(data[k].numpy().tobytes()).hexdigest()
            for k in ("x", "edge_index", "train_mask", "val_mask", "test_mask", "y")}


def protocol(data):
    study = read(ROOT / CONFIG)
    baseline = read(ROOT / study["baseline"])
    refs = read(BASE / "source_sha256.json")["files"]
    if source_fingerprints(ROOT, list(refs)) != refs or baseline != read(BASE / "config_snapshot.json"):
        raise ValueError("Baseline differs from release")
    files = [*refs, CONFIG, "B/analysis/representation.py", "src/results.py",
             "B/experiments/oversmoothing/b02_oversmoothing.py"]
    return dict(study=study, baseline=baseline, inputs=data_id(data), split_counts=inspect_masks(data),
                sources=source_fingerprints(ROOT, files), python=platform.python_version(),
                torch=str(torch.__version__), pyg=torch_geometric.__version__)


def check_history(rows, best, stop, limit, patience):
    if not rows or len(rows) != stop or stop > limit:
        raise ValueError("Missing epochs")
    winner, key = 0, (-math.inf, -math.inf)
    for i, row in enumerate(rows, 1):
        if int(row["epoch"]) != i or not all(math.isfinite(float(v)) for v in row.values()):
            raise ValueError("Invalid history")
        candidate = float(row["val_macro_f1"]), float(row["val_accuracy"])
        if candidate > key:
            key, winner = candidate, i
        if i - winner >= patience and i < stop:
            raise ValueError("Training continued beyond patience")
    if best != winner or stop != min(limit, winner + patience):
        raise ValueError("Wrong selected epoch or stop")


def layers(model, data, depth, seed):
    logits, hidden = get_representations(model, data)
    if len(hidden) != depth or not torch.equal(logits, hidden[-1]):
        raise ValueError("Wrong embedding count or logits")
    stats = []
    for i, h in enumerate([data.x, *hidden]):
        kind = "input" if i == 0 else "logits" if i == depth else "hidden"
        if h.shape != (2708, {"input": 1433, "hidden": 64, "logits": 7}[kind]):
            raise ValueError(f"Unexpected {kind} dimensions: {h.shape}")
        stats.append(dict(depth=depth, train_seed=seed, layer=i, kind=kind,
                          **representation_stats(h, data.edge_index)))
    return stats


def train_or_reuse(folder, data, lock, depth, seed, smoke=False):
    base = lock["baseline"]
    cfg = dict(base["models"]["gcn"], num_layers=depth)
    if depth == 2:
        source = BASE / "gcn" / f"seed_{seed:02d}"
        ref = read(source / "run.json")
        model, meta = load_best_model(source / "best.pt")
        if (ref["seed"] != seed or meta["run_config"] != cfg or meta["model_name"] != "gcn"
                or ref["best_epoch"] != meta["best_epoch"]
                or ref["best_val_metrics"] != meta["best_val_metrics"]):
            raise ValueError("Mismatched baseline weights")
        with (source / "history.csv").open(encoding="utf-8") as f:
            history = list(csv.DictReader(f))
        best, stop = ref["best_epoch"], ref["stopped_epoch"]
        weight = source / "best.pt"
    else:
        if smoke:
            cfg["max_epochs"] = 3
        run = train_model("gcn", data, RunConfig(**cfg), seed=seed, device="cpu")
        model, history = run.model, run.history
        best, stop = run.best_epoch, run.stopped_epoch
        if not smoke:
            weight = folder / "best.pt"
            save_checkpoint(weight, run, in_dim=data.num_node_features, out_dim=7)
    check_history(history, best, stop, cfg["max_epochs"], cfg["patience"])
    val = evaluate(model, data, mask=data.val_mask)
    stats = layers(model, data, depth, seed)
    print(f"depth={depth} seed={seed} best={best}/{stop} val_f1={val['macro_f1']:.5f}", flush=True)
    if smoke:
        return dict(depth=depth, best=best, val=val, layers=stats)
    save_json(folder / "config.json", cfg)
    save_history(folder / "history.csv", history)
    write_csv(folder / "layers.csv", stats)
    test = ref["final_test_metrics"] if depth == 2 else evaluate(model, data, mask=data.test_mask)
    record = dict(experiment=lock["study"]["experiment"], dataset=base["dataset"], split=base["split"],
                  split_counts=lock["split_counts"], model="gcn", device="cpu", config=cfg,
                  code_version=run_version(),
                  selection=base["selection"], depth=depth, seed=seed, train_seed=seed, best_epoch=best,
                  stopped_epoch=stop, parameter_count=sum(p.numel() for p in model.parameters()),
                  best_val_metrics=ref["best_val_metrics"] if depth == 2 else val,
                  final_test_metrics=test, history_file="history.csv", source_sha256=lock["sources"],
                  checkpoint_file=Path(os.path.relpath(weight, folder)).as_posix()
                  if depth == 2 else "best.pt", checkpoint_sha256=sha(weight),
                  origin="release" if depth == 2 else "trained")
    record["files"] = {name: sha(folder / name) for name in ("config.json", "history.csv", "layers.csv")}
    save_json(folder / "run.json", record)


def run_one(job):
    depth, seed, lock = job
    torch.set_num_threads(lock["study"]["threads"])
    dest = OUT / f"depth_{depth}" / f"seed_{seed:02d}"
    if not dest.exists():
        data = load_cora()
        if protocol(data) != lock:
            raise ValueError("Inputs changed after validation")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as tmp:
            train_or_reuse(Path(tmp), data, lock, depth, seed)
            Path(tmp).rename(dest)
    record = read(dest / "run.json")
    cfg = dict(lock["baseline"]["models"]["gcn"], num_layers=depth)
    if (record["train_seed"] != seed or record["depth"] != depth
            or record["source_sha256"] != lock["sources"] or record["config"] != cfg
            or sha(dest / record["checkpoint_file"]) != record["checkpoint_sha256"]
            or any(sha(dest / f) != digest for f, digest in record["files"].items())):
        raise ValueError(f"Run changed or mismatched: {dest}")
    with (dest / "layers.csv").open(encoding="utf-8") as f:
        points = list(csv.DictReader(f))
    return record, points


def summarize(results):
    metrics, layers_all = [], []
    for rec, points in results:
        layers_all.extend(points)
        row = {k: rec[k] for k in ("depth", "train_seed", "best_epoch", "stopped_epoch", "parameter_count")}
        for split, tag in [("val", "best_val_metrics"), ("test", "final_test_metrics")]:
            for k, v in rec[tag].items():
                row[split + "_" + k] = v
        for k in ("representation_spread", "normalized_spread", "edge_cosine_similarity"):
            row[k] = float(points[-2][k]) if points[-2][k] else None
        metrics.append(row)
    write_csv(OUT / "runs.csv", metrics)
    write_csv(OUT / "layers.csv", layers_all)
    summary = []
    for d in sorted({r["depth"] for r in metrics}):
        group = [r for r in metrics if r["depth"] == d]
        row = dict(depth=d, n=len(group), parameters=group[0]["parameter_count"])
        for key in list(group[0])[2:]:
            if key == "parameter_count":
                continue
            vals = [r[key] for r in group if r[key] is not None]
            row[key + "_n"] = len(vals)
            row[key + "_mean"] = statistics.mean(vals) if vals else None
            row[key + "_std"] = statistics.stdev(vals) if len(vals) > 1 else None
        summary.append(row)
    write_csv(OUT / "summary.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--formal", action="store_true")
    parser.add_argument("--workers", type=int, choices=(1, 2, 4), default=4)
    args = parser.parse_args()
    data = load_cora()
    lock = protocol(data)
    torch.set_num_threads(lock["study"]["threads"])
    depths = lock["study"]["depths"]
    if args.smoke:
        checks = [train_or_reuse(None, data, lock, d, 1, smoke=True) for d in depths]
        save_json(SMOKE, dict(protocol=lock, checks=checks))
        return
    if not SMOKE.exists() or read(SMOKE)["protocol"] != lock:
        raise ValueError("Run --smoke on these exact inputs before --formal")
    snapshot = OUT / "config_snapshot.json"
    if snapshot.exists() and read(snapshot) != lock:
        raise ValueError("Archive the previous study before running a new protocol")
    if not snapshot.exists():
        save_json(snapshot, lock)
    jobs = [(d, seed, lock) for d in depths for seed in lock["baseline"]["seed_list"]]
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(run_one, jobs))
    summarize(results)
    print(f"Verified {len(results)} runs")


if __name__ == "__main__":
    main()
