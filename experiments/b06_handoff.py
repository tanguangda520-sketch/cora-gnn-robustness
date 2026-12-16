"""Validate the B report against saved observations and package portable copies."""
import hashlib
import re
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from experiments.b05_analyze_results import ROOT, collect, read, sha
from experiments.b05_figures import PAGES

FIGS = ROOT/"artifacts/p4/figures"
OUT = ROOT/"artifacts/p5/final"
CHAPTERS = ROOT/"docs/b_chapters_6_7.md"
MARKER = r"!\[[^\]]*\]\(b_results/([\w-]+)\.png\)"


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
    return text.replace("](b_results/", "](figures/png/")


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
                raise ValueError(f"Changed P4 file {name}")
    return validate_report(text)


def write_package(target, files):
    hashes = []
    with ZipFile(target, "w", compression=ZIP_DEFLATED) as archive:
        for name, p in sorted(files.items()):
            data = p.read_bytes()
            archive.writestr(name, data)
            hashes.append(hashlib.sha256(data).hexdigest()+"  "+name)
        archive.writestr("SHA256SUMS.txt", "\n".join(hashes)+"\n")
    with ZipFile(target) as archive:
        if archive.testzip() or len(archive.namelist()) != len(files)+1:
            raise ValueError(f"Invalid archive {target}")


def main():
    text = verify()
    OUT.mkdir(exist_ok=True, parents=True)
    illustrated = OUT/"Cora_chapters_6_7.md"
    illustrated.write_text(text, encoding="utf-8")
    for key in re.findall(MARKER, CHAPTERS.read_text(encoding="utf-8")):
        path = OUT/f"figures/png/{key}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((FIGS/f"png/{key}.png").read_bytes())
    reports = {illustrated.name: illustrated, "README.md": ROOT/"docs/b_handoff.md",
               "defense.md": ROOT/"docs/b_defense.md"}
    for ext in ("docx", "pdf"):
        p = OUT/("Cora_chapters_6_7."+ext)
        if p.exists():
            reports[p.name] = p
    manifest = read(FIGS/"manifest.json")
    for name in [*manifest["output_sha256"], "manifest.json"]:
        reports["figures/"+name] = FIGS/name
    write_package(OUT/"Cora_B_report.zip", reports)
    code = {}
    for pattern in ("src/**/*.py", "experiments/*.py", "tests/*.py", "configs/*.json",
                    "docs/*.md", "docs/superpowers/plans/2026-12-15-cora-b-experiments.md",
                    "requirements.txt", "requirements-p4.txt", "results/cora_baseline_v1/**/*",
                    "results/oversmoothing/**/*", "results/heterophily/**/*"):
        for p in ROOT.glob(pattern):
            if p.is_file() and p.suffix in {".py", ".json", ".md", ".txt", ".csv", ".npy"}:
                code[p.relative_to(ROOT).as_posix()] = p
    for name in re.findall(MARKER, CHAPTERS.read_text(encoding="utf-8")):
        code[f"docs/b_results/{name}.png"] = ROOT/f"docs/b_results/{name}.png"
    for name in ("T6_depth.csv", "T7_rewiring.csv"):
        code[f"docs/b_results/{name}"] = ROOT/f"docs/b_results/{name}"
    code["README.md"] = ROOT/"docs/b_handoff.md"
    write_package(OUT/"Cora_B_reproduce.zip", code)
    print("Verified 7 table rows, 10 figures, training histories and two archives.")


if __name__ == "__main__":
    main()
