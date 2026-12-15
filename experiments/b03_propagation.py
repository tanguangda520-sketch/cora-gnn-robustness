"""Fixed propagation control. Inputs are Cora features and edges only."""
import json
from pathlib import Path
import torch

from src.analysis.representation import representation_stats
from src.analysis.propagation import propagate
from src.data import load_cora
from src.results import source_fingerprints, save_json, write_csv

ROOT = Path(__file__).resolve().parents[1]
CONFIG = "configs/b_oversmoothing.json"


def main():
    config = json.loads((ROOT / CONFIG).read_text(encoding="utf-8"))
    torch.set_num_threads(config["threads"])
    data = load_cora()
    out = ROOT / "results/oversmoothing/propagation"
    sources = source_fingerprints(ROOT, [CONFIG, "src/data.py", "src/analysis/representation.py",
                                         "src/analysis/propagation.py", "src/analysis/rewiring.py",
                                         "experiments/b03_propagation.py"])
    rows = []
    for k, h in propagate(data.x, data.edge_index, config["propagation_steps"]):
        if k == 0 and not torch.equal(h, data.x.double()):
            raise ValueError("Expected unmodified input at K=0")
        rows.append(dict(k=k, **representation_stats(h, data.edge_index)))
    write_csv(out / "metrics.csv", rows)
    save_json(out / "config.json", dict(source_sha256=sources, steps=config["propagation_steps"],
              dtype="float64", features="unmodified Planetoid Cora", self_loops=True,
              normalization="D(A+I)^(-1/2) (A+I) D(A+I)^(-1/2)"))
    print(f"Saved {len(rows)} propagation checkpoints")


if __name__ == "__main__":
    main()
