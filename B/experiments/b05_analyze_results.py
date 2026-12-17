"""Verify archived experiment tables, then regenerate figures without training."""
import math
from itertools import product
from pathlib import Path
from statistics import mean, stdev

from B import B_ROOT, ROOT
from B.experiments.oversmoothing.b02_oversmoothing import check_history, read, sha
from B.experiments.heterophily.b04_audit import csv_rows, references, summarize, metrics
from B.experiments.heterophily.b04_heterophily import MATRIX, fingerprint
from src.results import save_json, write_csv

DEPTH = B_ROOT / "results/oversmoothing"
REWIRE = B_ROOT / "results/heterophily"
OUT = B_ROOT / "artifacts/plots"
DEPTHS = (2, 4, 8)
SEEDS = range(1, 11)
STEPS = (0, 1, 2, 4, 8, 16, 32, 64)
RATIOS = (0, .25, .5, 1.)
SWAPS = (0, 1320, 2639, 5278)
STATS = ("representation_spread", "normalized_spread", "edge_cosine_similarity")
SCORES = ("test_accuracy", "test_macro_f1")


def index(rows, key, expected):
    result = {}
    for row in rows:
        cell = key(row)
        if cell in result:
            raise ValueError(f"Duplicate observation {cell}")
        result[cell] = row
    diff = set(expected) ^ result.keys()
    if diff:
        raise ValueError(f"Missing or unexpected observations {diff}")
    return result


def check(x, y, label):
    if not math.isfinite(float(x)) or not math.isclose(float(x), float(y), rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"{label}: {x} != {y}")


def run_key(row):
    count = int(row["successful_swaps"])
    if bool(count) != bool(row["rewire_seed"]):
        raise ValueError("Original graph must have no rewiring seed")
    return int(row["rewire_seed"] or 0), count, int(row["train_seed"])


def check_pairs(row, original, mlp):
    for k in SCORES:
        for name, ref in (("gain", mlp), ("delta", original)):
            check(row[f"{name}_{k}"], float(row[k])-float(ref[k]), name+" "+k)


def depth_contrast(runs, depth, seeds=SEEDS):
    return [100*(float(runs[depth, s]["test_accuracy"])-float(runs[2, s]["test_accuracy"]))
            for s in seeds]


def hidden_profile(layers, depth, key, seeds=SEEDS):
    return [mean(float(layers[depth, s, j][key]) for s in seeds) for j in range(1, depth)]


def numeric(row, keys):
    for k in keys:
        row[k] = float(row[k])
        if not math.isfinite(row[k]):
            raise ValueError(f"Nonfinite {k}")
    return row


def run_layers(rows, depth):
    if [int(r["layer"]) for r in rows] != list(range(depth + 1)):
        raise ValueError(f"Expected input, hidden layers and logits for depth {depth}")
    return rows


def load_depth(refs):
    def identity(r):
        return int(r["depth"]), int(r["train_seed"])

    runs = index(csv_rows(DEPTH/"runs.csv"), identity, product(DEPTHS, SEEDS))
    layers = index(csv_rows(DEPTH/"layers.csv"), lambda r: (*identity(r), int(r["layer"])),
                   [(d, s, j) for d, s in runs for j in range(d+1)])
    fixed = index(csv_rows(DEPTH/"propagation/metrics.csv"), lambda r: int(r["k"]), STEPS)
    for r in fixed.values():
        numeric(r, (*STATS, "zero_fraction", "valid_edges"))
        check(r["width"], 1433, "feature width")
        check(r["nodes"], 2708, "nodes")
    histories = {}
    for (d, s), row in runs.items():
        directory = DEPTH / f"depth_{d}/seed_{s:02d}"
        rec = read(directory/"run.json")
        if (rec["depth"], rec["train_seed"], rec["seed"]) != (d, s, s):
            raise ValueError(f"Unexpected identity in {directory}")
        for name in ("history.csv", "layers.csv"):
            if sha(directory/name) != rec["files"][name]:
                raise ValueError(f"Changed {directory/name}")
        hist = csv_rows(directory/"history.csv")
        check_history(hist, rec["best_epoch"], rec["stopped_epoch"], 200, 50)
        histories[d, s] = [numeric(r, ("train_loss", "val_macro_f1")) for r in hist]
        expected = {**metrics(rec), **{k: rec[k] for k in ("best_epoch", "stopped_epoch", "parameter_count")}}
        for k, v in expected.items():
            check(row[k], v, k)
        numeric(row, (*expected, *STATS))
        if d == 2:
            for k, v in metrics(refs["gcn", s]).items():
                check(row[k], v, "original "+k)
        for j, local in enumerate(run_layers(csv_rows(directory/"layers.csv"), d)):
            point = layers[d, s, j]
            kind, width = ("input", 1433) if j == 0 else ("logits", 7) if j == d else ("hidden", 64)
            if local != point or point["kind"] != kind or int(point["width"]) != width:
                raise ValueError(f"Misaligned layer {d, s, j}")
            numeric(point, (*STATS, "zero_fraction", "valid_edges"))
            if j in (0, d-1):
                for k in STATS:
                    check(point[k], (fixed[0] if j == 0 else row)[k], k)
    summary = []
    for d in DEPTHS:
        group = [runs[d, s] for s in SEEDS]
        entry = dict(depth=d, n=len(group), parameters=int(group[0]["parameter_count"]))
        for k in (*SCORES, "best_epoch", "stopped_epoch", *STATS):
            values = [r[k] for r in group]
            entry[k+"_mean"], entry[k+"_sd"] = mean(values), stdev(values)
        diff = depth_contrast(runs, d)
        entry.update(delta_vs_2_pp=mean(diff), delta_sd_pp=stdev(diff),
                     lower_than_2=sum(x < 0 for x in diff),
                     final_train_loss=mean(histories[d, s][-1]["train_loss"] for s in SEEDS))
        summary.append(entry)
    return runs, layers, histories, fixed, summary


def load_rewiring(lock, refs):
    audit = read(REWIRE/"audit.json")
    if fingerprint(lock) != audit["protocol_sha256"]:
        raise ValueError("Changed rewiring snapshot")
    for name in ("runs.csv", "graph_summary.csv", "summary.csv", "paired_by_seed.csv"):
        if sha(REWIRE/name) != audit["table_sha256"][name]:
            raise ValueError(f"Changed {name}, run the rewiring audit first")
    runs = index(csv_rows(REWIRE/"runs.csv"), run_key, MATRIX+[(0, 0, s) for s in SEEDS])
    graphs = index(csv_rows(REWIRE/"graph_summary.csv"),
                   lambda r: run_key(dict(r, train_seed=1))[:2], {k[:2] for k in runs})
    fields = ("edge_homophily", "random_mixing", "adjusted_homophily")
    for (g, count), graph in graphs.items():
        frozen = lock["graphs"][f"{g}_{count}"]
        for k, v in frozen.items():
            if graph[k] != ("" if v is None else str(v)):
                raise ValueError(f"Changed graph {g} {count} {k}")
        graph["components"] = int(graph["components"])
        numeric(graph, (*fields, "target_ratio", "rewire_ratio", "retention",
                        "largest_fraction", "test_accuracy_mean", "test_macro_f1_mean",
                        "gain_test_accuracy_mean", "gain_test_accuracy_seed_std"))
        h, null, adj = (graph[k] for k in fields)
        check(adj, (h-null)/(1-null), "adjusted homophily")
        check(graph["target_ratio"], RATIOS[SWAPS.index(count)], "target ratio")
        check(graph["rewire_ratio"], count/5278, "swap intensity")
        for s in SEEDS:
            row = runs[g, count, s]
            numeric(row, ("target_ratio", "rewire_ratio", *[k for k in row if k.startswith(
                ("test_", "val_", "gain_", "delta_"))]))
            if row["edge_sha256"] != graph["edge_sha256"]:
                raise ValueError("Wrong graph")
            for k in (*fields, "target_ratio", "rewire_ratio"):
                check(row[k], graph[k], k)
            check_pairs(row, metrics(refs["gcn", s]), metrics(refs["mlp", s]))
            if not g:
                for k in SCORES:
                    check(row["delta_"+k], 0, "original")
        for k in (*SCORES, "gain_test_accuracy"):
            values = [runs[g, count, s][k] for s in SEEDS]
            check(graph[k+"_mean"], mean(values), k)
            check(graph[k+"_seed_std"], stdev(values), k)
    summary, paired = summarize(list(runs.values()), list(graphs.values()), RATIOS)
    for name, rows, keys in (("summary", summary, ("target_ratio",)),
                             ("paired_by_seed", paired, ("target_ratio", "train_seed"))):
        def identity(row):
            return tuple(float(row[k]) for k in keys)
        recorded = index(csv_rows(REWIRE/(name+".csv")), identity, map(identity, rows))
        for r in rows:
            for k, v in r.items():
                old = recorded[identity(r)][k]
                if v is None and old == "":
                    continue
                check(old, v, k)
    return graphs, summary


def collect():
    lock = read(REWIRE/"config_snapshot.json")
    if sha(ROOT/"results/cora_baseline_v1/runs.csv") != lock["baseline_runs_sha256"]:
        raise ValueError("Changed baseline")
    refs = references(lock["baseline"])
    mlp = {k: mean(metrics(refs["mlp", s])[k] for s in SEEDS) for k in SCORES}
    return (*load_depth(refs), *load_rewiring(lock, refs), mlp)


def main():
    from tempfile import TemporaryDirectory
    from zipfile import ZipFile, ZIP_DEFLATED
    from B.experiments.b05_figures import export, PAGES

    data = collect()
    runs, layers, histories, fixed, depths, graphs, ratios, mlp = data
    OUT.mkdir(exist_ok=True, parents=True)
    dest = OUT/"figures"
    with TemporaryDirectory(dir=OUT) as tmp:
        stage = Path(tmp)
        font = export(data, hidden_profile, stage)
        write_csv(stage/"tables/T6_depth.csv", depths)
        write_csv(stage/"tables/T7_rewiring.csv", ratios)
        inputs = [DEPTH/"runs.csv", DEPTH/"layers.csv", DEPTH/"propagation/metrics.csv",
                  REWIRE/"audit.json", REWIRE/"config_snapshot.json", ROOT/"results/cora_baseline_v1/runs.csv",
                  *sorted(DEPTH.glob("depth_*/seed_*/history.csv")), *sorted(REWIRE.glob("*.csv"))]
        hashes = {p.relative_to(stage).as_posix(): sha(p) for p in stage.rglob("*") if p.is_file()}
        if len(hashes) != 23:
            raise ValueError("Incomplete figure set")
        save_json(stage/"manifest.json", dict(
            font=font, pages=PAGES, dpi=300, depth_runs=len(runs), layers=len(layers),
            epochs=sum(map(len, histories.values())), steps=sorted(fixed), graphs=len(graphs),
            mlp=mlp, input_sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in inputs},
            output_sha256=hashes))
        with ZipFile(OUT/"Cora_figures.zip", "w", compression=ZIP_DEFLATED) as archive:
            for p in sorted(stage.rglob("*")):
                if p.is_file():
                    archive.write(p, p.relative_to(stage))
        for p in stage.rglob("*"):
            if p.is_file():
                path = dest/p.relative_to(stage)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(p.read_bytes())
    print(f"Verified sources and exported 10 figures, 2 tables and 12 pages to {dest}")


if __name__ == "__main__":
    main()
