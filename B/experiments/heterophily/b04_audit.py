"""Re-evaluate the locked rewiring matrix and form seed-matched comparisons."""
import csv
import math
from itertools import product
from pathlib import Path
from statistics import mean, stdev

import torch

from B.experiments.oversmoothing.b02_oversmoothing import read, sha
from B.experiments.heterophily.b04_heterophily import (
    BASE, LOCK, MATRIX, OUT, check_matrix, fingerprint, folder_for,
    load_graph, protocol, verify_run,
)
from src.data import load_cora
from src.results import save_json, write_csv
from src.runner import evaluate, load_best_model

TOL = 1e-7
METRICS = ("loss", "accuracy", "macro_f1")
SPLITS = {"val": "best_val_metrics", "test": "final_test_metrics"}
SCORES = [f"{split}_{key}" for split in SPLITS for key in METRICS]
PAIRED = [k for k in SCORES if not k.endswith("loss")]
COLUMNS = SCORES + [f"{prefix}_{k}" for prefix in ("gain", "delta") for k in PAIRED]


def homophily(edges, labels):
    """Use both directions of the previously verified loop-free graph."""
    u, v = edges
    if not u.numel():
        raise ValueError("No edges")
    h = (labels[u] == labels[v]).double().mean().item()
    q = torch.bincount(labels[u]).double() / u.numel()
    null = q.square().sum().item()
    if null >= 1:
        raise ValueError("Degenerate endpoint distribution")
    return dict(edge_homophily=h, random_mixing=null, adjusted_homophily=(h-null)/(1-null))


def average_by(rows, field, columns):
    groups = {}
    for row in rows:
        groups.setdefault(row[field], []).append(row)
    return [{field: value, **{k: mean(r[k] for r in group) for k in columns}}
            for value, group in groups.items()]


def aggregate(rows, columns):
    graphs = average_by(rows, "rewire_seed", columns)
    seeds = average_by(rows, "train_seed", columns)
    if len(rows) != len(graphs)*len(seeds) or len({
        (r["rewire_seed"], r["train_seed"]) for r in rows
    }) != len(rows):
        raise ValueError("Unbalanced seed matrix")
    result = {}
    for k in columns:
        result[k+"_mean"] = mean(r[k] for r in graphs)
        for axis, group in (("graph", graphs), ("seed", seeds)):
            result[f"{k}_{axis}_std"] = stdev(r[k] for r in group) if len(group) > 1 else None
    return result


def csv_rows(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def metrics(record):
    scores = {f"{split}_{k}": record[field][k] for split, field in SPLITS.items() for k in METRICS}
    if not all(math.isfinite(v) for v in scores.values()):
        raise ValueError("Nonfinite metric")
    return scores


def references(base):
    refs = {}
    for row in csv_rows(BASE / "runs.csv"):
        model, seed = row["model"], int(row["seed"])
        ref = read(BASE / model / f"seed_{seed:02d}" / "run.json")
        if ((model, seed) in refs or (ref["model"], ref["seed"]) != (model, seed)
                or ref["config"] != base["models"][model]
                or any(float(row[k]) != v for k, v in metrics(ref).items())
                or any(int(row[k]) != ref[k] for k in ("best_epoch", "stopped_epoch", "parameter_count"))):
            raise ValueError(f"Bad reference {model} {seed}")
        refs[model, seed] = ref
    if set(refs) != set(product(("gcn", "mlp"), range(1, 11))):
        raise ValueError("Missing references")
    return refs


def inspect_run(cell, lock, data):
    record = verify_run(cell, lock)
    folder = folder_for(cell)
    model, meta = load_best_model(folder / "best.pt", device="cpu")
    base, graph = lock["baseline"], record["graph"]
    expected = {k: base[k] for k in ("dataset", "split", "device", "selection")}
    expected.update({k: graph[k] for k in ("rewire_seed", "perturb_seed", "rewire_ratio", "target_ratio")})
    expected.update(model="gcn", experiment="b_heterophily", split_counts=lock["split_counts"],
                    source_sha256=lock["source_sha256"], checkpoint_file="best.pt",
                    history_file="history.csv", parameter_count=sum(p.numel() for p in model.parameters()))
    checkpoint = dict(format_version=1, model_name="gcn", in_dim=data.num_node_features,
                      out_dim=int(data.y.max())+1, run_config=record["config"],
                      best_epoch=record["best_epoch"], best_val_metrics=record["best_val_metrics"])
    if meta != checkpoint or any(record[k] != v for k, v in expected.items()):
        raise ValueError(f"Metadata mismatch {cell}")
    selected = csv_rows(folder / "history.csv")[record["best_epoch"]-1]
    scores = metrics(record)
    if any(float(selected["val_"+k]) != scores["val_"+k] for k in METRICS):
        raise ValueError(f"Wrong history row {cell}")
    differences = {}
    for split in SPLITS:
        actual = evaluate(model, data, mask=data[split+"_mask"])
        for k in METRICS:
            key = f"{split}_{k}"
            diff = abs(actual[k] - scores[key])
            if not diff <= TOL:
                raise ValueError(f"Inference mismatch {cell} {key} {diff}")
            differences[key] = diff
    return record, differences


def pair(record, refs):
    seed = record["seed"]
    scores = metrics(record)
    for prefix, model in (("gain", "mlp"), ("delta", "gcn")):
        ref = metrics(refs[model, seed])
        scores.update({f"{prefix}_{k}": scores[k] - ref[k] for k in PAIRED})
    return dict(train_seed=seed, best_epoch=record["best_epoch"], stopped_epoch=record["stopped_epoch"],
                parameter_count=record["parameter_count"], **scores)


def summarize(rows, graphs, ratios):
    summary, paired = [], []
    for ratio in ratios:
        group = [r for r in rows if r["target_ratio"] == ratio]
        meta = [r for r in graphs if r["target_ratio"] == ratio]
        common = dict(target_ratio=ratio, rewire_ratio=meta[0]["rewire_ratio"],
                      successful_swaps=meta[0]["successful_swaps"], graph_count=len(meta))
        stats = dict(**common, run_count=len(group))
        for k in ("edge_homophily", "random_mixing", "adjusted_homophily", "retention",
                  "components", "largest_fraction"):
            vals = [g[k] for g in meta]
            stats[k+"_mean"] = mean(vals)
            stats[k+"_graph_std"] = stdev(vals) if len(vals) > 1 else None
        summary.append({**stats, **aggregate(group, COLUMNS)})
        paired.extend({**common, **p} for p in average_by(group, "train_seed", COLUMNS))
    return summary, paired


def main():
    torch.set_num_threads(2)
    data = load_cora()
    lock = read(LOCK)
    if protocol(data) != lock:
        raise ValueError("Protocol changed")
    refs = references(lock["baseline"])
    folders = {p.parent for p in (OUT / "runs").rglob("run.json")}
    if folders != {folder_for(cell) for cell in MATRIX}:
        raise ValueError("Unexpected or missing run directories")
    rows, graphs, checks, cells = [], [], [], []
    for graph in lock["graphs"].values():
        modified = data.clone()
        modified.edge_index = load_graph(graph)
        info = {**graph, **homophily(modified.edge_index, data.y)}
        group = []
        for seed in lock["baseline"]["seed_list"]:
            if graph["successful_swaps"]:
                cell = graph["rewire_seed"], graph["successful_swaps"], seed
                record, errors = inspect_run(cell, lock, modified)
                cells.append(cell)
                checks.append(dict(rewire_seed=cell[0], successful_swaps=cell[1],
                                   train_seed=seed, **errors))
            else:
                record = refs["gcn", seed]
            group.append({**info, **pair(record, refs)})
        rows.extend(group)
        for k in COLUMNS:
            info[k+"_mean"] = mean(r[k] for r in group)
            info[k+"_seed_std"] = stdev(r[k] for r in group)
        graphs.append(info)
    check_matrix(cells)
    if len({g["random_mixing"] for g in graphs}) != 1:
        raise ValueError("Degree-weighted label proportions changed")
    summary, paired = summarize(rows, graphs, lock["config"]["ratios"])
    tables = {"runs.csv": rows, "graph_summary.csv": graphs, "summary.csv": summary,
              "paired_by_seed.csv": paired, "inference_errors.csv": checks}
    for file, table in tables.items():
        write_csv(OUT / file, table)
    audit = dict(protocol_sha256=fingerprint(lock), audit_source_sha256=sha(Path(__file__)),
                 new_runs=len(cells), original_gcn_runs=len(rows)-len(cells),
                 references=len(refs), graph_count=len(graphs), atol=TOL,
                 metrics_checked=len(checks)*len(SCORES),
                 max_absolute_errors={k: max(r[k] for r in checks) for k in SCORES},
                 table_sha256={name: sha(OUT / name) for name in tables})
    save_json(OUT / "audit.json", audit)
    print(audit)


if __name__ == "__main__":
    main()
