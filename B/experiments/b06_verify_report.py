"""Check chapter tables and figures against the saved experiment records."""
import re

from B import B_ROOT, ROOT
from B.experiments.b05_analyze_results import OUT, collect, read, sha
from B.experiments.b05_figures import PAGES

FIGS = OUT / "figures"
CHAPTERS = B_ROOT / "docs/b_chapters_6_7.md"
MARKER = r"!\[[^\]]*\]\(\.\./figures/([\w-]+)\.png\)"


def training_evidence(runs, histories, depth):
    count = 0
    for cell, hist in histories.items():
        if cell[0] == depth:
            selected = hist[int(runs[cell]["best_epoch"])-1]
            last = hist[-1]
            count += (float(last["train_loss"]) < float(selected["train_loss"]) and
                      float(last["val_loss"]) > float(selected["val_loss"]))
    return count


def validate_report(text):
    names = [p for p in PAGES if not p.startswith("T")]
    if re.findall(MARKER, text) != names:
        raise ValueError("Missing, duplicate or misordered figures")
    for name in names:
        if not (B_ROOT / "figures" / f"{name}.png").is_file():
            raise ValueError(f"Missing figure {name}")


def verify():
    data = collect()
    runs, layers, histories, fixed, summary, graphs, ratios, mlp = data
    counts = [training_evidence(runs, histories, d) for d in (2, 4, 8)]
    if counts != [3, 10, 7]:
        raise ValueError(f"Recheck section 6.2: {counts}")
    text = CHAPTERS.read_text(encoding="utf-8")
    expected = []
    for r in summary:
        expected.append(f"|{r['depth']}|{r['parameters']:,}|"
                        f"{100*r['test_accuracy_mean']:.2f} ± {100*r['test_accuracy_sd']:.2f}|"
                        f"{r['test_macro_f1_mean']:.4f} ± {r['test_macro_f1_sd']:.4f}|"
                        f"{r['normalized_spread_mean']:.4f}|{r['edge_cosine_similarity_mean']:.4f}|")
    for r in ratios:
        rate = format(r["target_ratio"], ".2f") if r["target_ratio"] else "0"
        gain = format(r["gain_test_accuracy_mean"]*100, "+.2f").replace("-", "−")
        expected.append(f"|{rate}|{r['edge_homophily_mean']:.4f}|{r['adjusted_homophily_mean']:.4f}|"
                        f"{100*r['test_accuracy_mean']:.2f}|{r['test_macro_f1_mean']:.4f}|{gain}|")
    if [s for s in text.splitlines() if re.match(r"^\|\d", s)] != expected:
        raise ValueError("Report tables differ from experiment results")
    manifest = read(FIGS/"manifest.json")
    for base, role in ((ROOT, "input_sha256"), (FIGS, "output_sha256")):
        for name, digest in manifest[role].items():
            if sha(base/name) != digest:
                raise ValueError(f"Changed plot input or output {name}")
    validate_report(text)


if __name__ == "__main__":
    verify()
    print("Verified 7 table rows, 10 figure references and training histories.")
