"""Generate P2 label-free graph snapshots. No training, no label statistics."""
import json
import math
import platform
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from src.analysis.rewiring import graph_stats, rewire_series
from src.data import load_cora
from src.results import source_fingerprints, save_json, write_csv

ROOT = Path(__file__).resolve().parents[1]
CONFIG = "configs/b_heterophily.json"
OUT = ROOT / "results/heterophily/graphs"


def generate(out, edges, n, cfg):
    original = edges.clone()
    size = edges.size(1) // 2
    targets = cfg["swap_targets"]
    ratios = cfg["ratios"]
    if (size != cfg["undirected_edges"] or ratios[0] != 0 or
            targets != [math.floor(r * size + 0.5) for r in ratios]):
        raise ValueError("Inconsistent swap counts")
    rows = []
    for seed in cfg["rewire_seeds"]:
        series = rewire_series(edges, n, targets, seed)
        for ratio, (count, graph, attempts) in zip(ratios, series, strict=True):
            if count == 0 and rows:
                continue
            name = f"seed_{seed}_swaps_{count}.npy" if count else "original.npy"
            meta = graph_stats(original, graph, n)
            np.save(out / name, graph.numpy(), allow_pickle=False)
            rows.append(dict(file=name, rewire_seed=seed if count else None,
                             perturb_seed=seed if count else None,
                             target_ratio=ratio, rewire_ratio=count/size,
                             successful_swaps=count, attempts=attempts, **meta))
    if not torch.equal(edges, original) or len({r["edge_sha256"] for r in rows}) != len(rows):
        raise ValueError("Mutated source or repeated graph")
    write_csv(out / "graph_stats.csv", rows)
    sources = source_fingerprints(ROOT, [CONFIG, "src/data.py", "src/analysis/rewiring.py",
                                         "experiments/b04_prepare_graphs.py"])
    save_json(out / "config.json", dict(config=cfg, source_sha256=sources,
                                       python=platform.python_version(), torch=str(torch.__version__)))
    return rows


def main():
    cfg = json.loads((ROOT / CONFIG).read_text(encoding="utf-8"))
    data = load_cora()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUT.parent) as temp:
        folder = Path(temp)
        rows = generate(folder, data.edge_index, data.num_nodes, cfg)
        if OUT.exists():
            for path in folder.iterdir():
                if path.read_bytes() != (OUT / path.name).read_bytes():
                    raise ValueError(f"Archive existing snapshots before replacing {path.name}")
        else:
            folder.rename(OUT)
    print(f"Verified {len(rows)} graphs including the original")


if __name__ == "__main__":
    main()
