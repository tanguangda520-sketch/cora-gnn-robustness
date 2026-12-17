"""Plot paired robustness changes from the saved summary table."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
SUMMARY = ROOT / "C/results/robustness/summary.csv"
OUT = ROOT / "C/figures/robustness_curves.png"
MODELS = (("mlp", "MLP"), ("gcn", "GCN"))
METRICS = (("accuracy_delta", "Accuracy"), ("macro_f1_delta", "Macro-F1"))
CONDITIONS = (
    ("edge_drop", "Edge deletion", "#2878B5"),
    ("edge_add", "Edge addition", "#D1495B"),
    ("feature_mask", "Feature masking", "#2A9D8F"),
)


def main():
    with SUMMARY.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True, sharey="col")
    handles = []
    for row_index, (model, model_title) in enumerate(MODELS):
        clean = next(
            row for row in rows
            if row["model"] == model and row["perturbation"] == "clean"
        )
        for column_index, (metric, metric_title) in enumerate(METRICS):
            axis = axes[row_index, column_index]
            axis.axhline(0, color="#666666", linewidth=0.8, zorder=1)
            for kind, label, color in CONDITIONS:
                group = [clean] + sorted(
                    (
                        row for row in rows
                        if row["model"] == model and row["perturbation"] == kind
                    ),
                    key=lambda row: float(row["rate"]),
                )
                x = [100 * float(row["rate"]) for row in group]
                mean = [100 * float(row[f"{metric}_mean"]) for row in group]
                std = [100 * float(row[f"{metric}_std"]) for row in group]
                lower = [value - spread for value, spread in zip(mean, std)]
                upper = [value + spread for value, spread in zip(mean, std)]
                line = axis.plot(x, mean, marker="o", linewidth=2, label=label, color=color)[0]
                axis.fill_between(x, lower, upper, color=color, alpha=0.13, linewidth=0)
                if row_index == 0 and column_index == 0:
                    handles.append(line)
            axis.set_xticks([0, 5, 10, 20])
            axis.set_xlim(-1, 21)
            axis.grid(alpha=0.2, linewidth=0.7)
            axis.set_title(f"{model_title} — {metric_title}", fontsize=12, weight="bold")
            if row_index == 1:
                axis.set_xlabel("Perturbation rate (%)")

    fig.suptitle("Frozen Cora models under random input perturbations", fontsize=15, weight="bold")
    fig.supylabel("Change from clean input (percentage points)")
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.925), ncol=3, frameon=False)
    fig.subplots_adjust(left=0.1, top=0.82, hspace=0.3, wspace=0.12)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure to {OUT}")


if __name__ == "__main__":
    main()
