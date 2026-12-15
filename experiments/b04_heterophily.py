"""B P3: validate graph snapshots, then train one GCN per graph and seed."""
import argparse
import csv
import hashlib
import json
import platform
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch_geometric

from experiments.b02_oversmoothing import check_history, read, sha
from src.analysis.rewiring import graph_stats, rewire_series
from src.data import inspect_masks, load_cora
from src.results import save_history, save_json, source_fingerprints
from src.runner import RunConfig, evaluate, save_checkpoint, train_model

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/heterophily"
GRAPHS = OUT / "graphs"
BASE = ROOT / "results/cora_baseline_v1"
LOCK = OUT / "config_snapshot.json"
CHECKS = ROOT / "artifacts/p3/validation.json"
MATRIX = list(product((1001, 1002, 1003), (1320, 2639, 5278), range(1, 11)))


def check_matrix(cells):
    if sorted(cells) != MATRIX:
        raise ValueError("Expected 90 unique (graph seed, swaps, train seed) combinations")


def data_id(data):
    return {k: hashlib.sha256(data[k].numpy().tobytes()).hexdigest()
            for k in ("x", "edge_index", "train_mask", "val_mask", "test_mask", "y")}


def load_graph(meta):
    path = GRAPHS / meta["file"]
    if sha(path) != meta["file_sha256"]:
        raise ValueError(f"Changed graph: {path}")
    return torch.from_numpy(np.load(path, allow_pickle=False))


def verify_graphs(data, cfg):
    """Replay the label-free P2 chains, checking every frozen graph and identity."""
    with (GRAPHS / "graph_stats.csv").open(encoding="utf-8") as f:
        manifest = list(csv.DictReader(f))
    indexed = {(int(r["rewire_seed"] or 0), int(r["successful_swaps"])): r for r in manifest}
    if len(indexed) != 10 or len(manifest) != 10:
        raise ValueError("Invalid P2 graph manifest")
    graphs = {}
    for seed in cfg["rewire_seeds"]:
        series = rewire_series(data.edge_index, data.num_nodes, cfg["swap_targets"], seed)
        for ratio, (count, replay, attempts) in zip(cfg["ratios"], series, strict=True):
            if not count and graphs:
                continue
            gid = seed if count else 0
            row = indexed[gid, count]
            name = f"seed_{seed}_swaps_{count}.npy" if count else "original.npy"
            meta = dict(file=name, file_sha256=sha(GRAPHS / name), rewire_seed=gid or None,
                        perturb_seed=gid or None, successful_swaps=count, attempts=attempts,
                        target_ratio=ratio, rewire_ratio=count / cfg["undirected_edges"])
            edges = load_graph(meta)
            meta.update(graph_stats(data.edge_index, edges, data.num_nodes))
            if not torch.equal(edges, replay) or any(
                row[k] != ("" if v is None else str(v)) for k, v in meta.items() if k != "file_sha256"
            ):
                raise ValueError(f"Inconsistent P2 metadata: {name}")
            graphs[f"{gid}_{count}"] = meta
    check_matrix([(g["rewire_seed"], g["successful_swaps"], s)
                  for g in graphs.values() if g["successful_swaps"] for s in range(1, 11)])
    return graphs


def protocol(data):
    cfg = read(ROOT / "configs/b_heterophily.json")
    base = read(ROOT / cfg["baseline"])
    p2 = read(GRAPHS / "config.json")
    sources = {**read(BASE / "source_sha256.json")["files"], **p2["source_sha256"]}
    if (base != read(BASE / "config_snapshot.json") or cfg != p2["config"]
            or source_fingerprints(ROOT, list(sources)) != sources
            or base["seed_list"] != list(range(1, 11))):
        raise ValueError("Reference config or source mismatch")
    sources.update(source_fingerprints(ROOT, ["src/results.py", "experiments/b02_oversmoothing.py",
                                               "experiments/b04_heterophily.py"]))
    return dict(config=cfg, baseline=base, source_sha256=sources, inputs=data_id(data),
                split_counts=inspect_masks(data), graphs=verify_graphs(data, cfg),
                baseline_runs_sha256=sha(BASE / "runs.csv"), threads=2,
                python=platform.python_version(), torch=str(torch.__version__),
                pyg=torch_geometric.__version__)


def fingerprint(lock):
    return hashlib.sha256(json.dumps(lock, sort_keys=True).encode()).hexdigest()


def folder_for(cell):
    g, count, seed = cell
    return OUT / "runs" / f"graph_{g}_{count}" / f"seed_{seed:02d}"


def verify_run(cell, lock):
    g, count, seed = cell
    folder = folder_for(cell)
    record = read(folder / "run.json")
    cfg = lock["baseline"]["models"]["gcn"]
    if (record["protocol_sha256"] != fingerprint(lock) or record["seed"] != seed
            or record["train_seed"] != seed or record["graph"] != lock["graphs"][f"{g}_{count}"]
            or record["config"] != cfg or read(folder / "config.json") != cfg
            or any(sha(folder / k) != record["files"][k] for k in ("best.pt", "history.csv"))):
        raise ValueError(f"Run mismatch: {cell}")
    with (folder / "history.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    check_history(rows, record["best_epoch"], record["stopped_epoch"], cfg["max_epochs"], cfg["patience"])
    return record


def run(cell, lock):
    g, count, seed = cell
    dest = folder_for(cell)
    if dest.exists():
        verify_run(cell, lock)
        return "reused"
    torch.set_num_threads(lock["threads"])
    data = load_cora()
    if data_id(data) != lock["inputs"]:
        raise ValueError("Changed Cora inputs")
    graph = lock["graphs"][f"{g}_{count}"]
    modified = data.clone()
    modified.edge_index = load_graph(graph)
    base = lock["baseline"]
    cfg = base["models"]["gcn"]
    result = train_model("gcn", modified, RunConfig(**cfg), seed=seed, device="cpu")
    check_history(result.history, result.best_epoch, result.stopped_epoch, cfg["max_epochs"], cfg["patience"])
    if data_id(data) != lock["inputs"]:
        raise ValueError("Original data changed")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        folder = Path(temp)
        save_json(folder / "config.json", cfg)
        save_history(folder / "history.csv", result.history)
        save_checkpoint(folder / "best.pt", result, in_dim=data.num_node_features, out_dim=7)
        scores = evaluate(result.model, modified, mask=modified.test_mask)
        record = dict(experiment="b_heterophily", model="gcn", graph=graph,
                      dataset=base["dataset"], split=base["split"], split_counts=lock["split_counts"],
                      config=cfg, seed=seed, train_seed=seed, **{k: graph[k] for k in
                      ("rewire_seed", "perturb_seed", "rewire_ratio", "target_ratio")},
                      protocol_sha256=fingerprint(lock), source_sha256=lock["source_sha256"],
                      selection=base["selection"], device="cpu",
                      parameter_count=sum(p.numel() for p in result.model.parameters()),
                      best_epoch=result.best_epoch, stopped_epoch=result.stopped_epoch,
                      best_val_metrics=result.best_val_metrics, final_test_metrics=scores,
                      history_file="history.csv", checkpoint_file="best.pt",
                      files={k: sha(folder / k) for k in ("best.pt", "history.csv")})
        save_json(folder / "run.json", record)
        folder.rename(dest)
    return "trained"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validate", action="store_true")
    mode.add_argument("--formal", action="store_true")
    parser.add_argument("--workers", type=int, choices=(1, 2, 4), default=4)
    args = parser.parse_args()
    torch.set_num_threads(2)
    data = load_cora()
    lock = protocol(data)
    if args.validate:
        probe = data.clone()
        probe.edge_index = load_graph(lock["graphs"]["1001_1320"])
        cfg = dict(lock["baseline"]["models"]["gcn"], max_epochs=3)
        result = train_model("gcn", probe, RunConfig(**cfg), seed=1, device="cpu")
        if data_id(data) != lock["inputs"]:
            raise ValueError("Smoke check mutated the clean graph")
        save_json(CHECKS, dict(protocol_sha256=fingerprint(lock), val=result.best_val_metrics))
        print("Verified 10 graph snapshots, validation only:", result.best_val_metrics)
        return
    if not CHECKS.exists() or read(CHECKS)["protocol_sha256"] != fingerprint(lock):
        raise ValueError("Run --validate before --formal on the same inputs")
    if LOCK.exists() and read(LOCK) != lock:
        raise ValueError("Archive prior results before changing protocol")
    if not LOCK.exists():
        save_json(LOCK, lock)
    pending = []
    for cell in MATRIX:
        if folder_for(cell).exists():
            verify_run(cell, lock)
        else:
            pending.append(cell)
    print("Pending:", len(pending), "verified:", len(MATRIX) - len(pending), flush=True)
    for attempt in range(2):
        if not pending:
            break
        failed = []
        with ProcessPoolExecutor(args.workers) as pool:
            tasks = {pool.submit(run, cell, lock): cell for cell in pending}
            for i, task in enumerate(as_completed(tasks), 1):
                try:
                    print(attempt, i, tasks[task], task.result(), flush=True)
                except Exception as exc:
                    print(tasks[task], repr(exc), flush=True)
                    failed.append(tasks[task])
        pending = failed
    if pending:
        raise RuntimeError(f"Unfinished runs: {pending}")
    for cell in MATRIX:
        verify_run(cell, lock)
    print("All 90 runs present; run experiments.b04_audit next.")


if __name__ == "__main__":
    main()
