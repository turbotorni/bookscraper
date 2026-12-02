"""Generate notebooks/P4_svm.ipynb (P4's section of the group notebook).

    python scripts/make_notebook.py            # write the notebook
    python scripts/make_notebook.py --execute  # write + run it top to bottom (end-to-end check)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

CELLS = [
    md("""# P4 · Linear SVM on stylometric and metadata features

**Question (R1, R2):** how much does writing style add over metadata when predicting whether a Gutenberg book is popular
*within its genre*, and which single features go with popularity?

**Technique not taught in the course:** a regularised linear support vector machine (hinge loss, L2 penalty).
All of P4's code lives in the `p4svm` package; this notebook calls it and shows the results.

**How to run**
* `MODE = "full"`: the group's data and split, label = the group's `success_category`.
* `MODE = "full_downloads"`: same books and split, label = top vs bottom quartile of downloads within genre (plan v4).
* `MODE = "sample"`: the stand-in files from November (pipeline check only).
* `RUN_EXPERIMENTS = False` (default) loads the cached results in `results/<MODE>/`, so the notebook runs in seconds;
  set it to `True` to recompute everything (one to one and a half hours on the full data).
* The held-out authors are **not** evaluated here. That happens once, from the terminal: `python -m p4svm final --mode full`."""),
    code("""import json, sys
from pathlib import Path
import pandas as pd
from IPython.display import Image, Markdown, display

P4_DIR = Path.cwd() if (Path.cwd() / "p4svm").exists() else Path.cwd().parent
sys.path.insert(0, str(P4_DIR))
from p4svm import build_design, load_dataset, run_svm, validate_dir
from p4svm import config
from p4svm.experiments import Runner
from p4svm.model import build_pipeline

MODE = "full"            # "full" | "full_downloads" | "sample"
RUN_EXPERIMENTS = False  # True = recompute all experiments
QUICK = True             # smaller grids / 30 permutations when recomputing
pd.set_option("display.precision", 3)"""),
    md("## 1. Contract files\nEvery input is one of the agreed files (plan v4, p. 3), joined on `book_id`."),
    code("""rep = validate_dir(config.data_dir(MODE))
print("all required files OK:", rep["ok"])
pd.DataFrame([{"file": k, "present": v.get("present"), "rows": v.get("rows"), "problems": "; ".join(v.get("problems", []))}
              for k, v in rep["files"].items()])"""),
    md("## 2. Design matrix\nLabelled books that have every feature file; held-out authors are set aside for the single final test."),
    code("""ds = load_dataset(config.data_dir(MODE))
design = build_design(ds, label_source=config.LABEL_SOURCE[MODE])
dev = design.subset(~design.heldout & ~pd.Series(design.groups).isin(design.groups[design.heldout]).to_numpy())
print(f"{design.n} labelled books, {dev.n} for development ({len(set(dev.groups))} authors), "
      f"{int(design.heldout.sum())} held out")
print({k: len(v) for k, v in design.blocks.items()}, "features per family")
dev.rows.groupby("genre")["label"].agg(books="size", popular="sum")"""),
    md("""## 3. One model, end to end
`run_svm` = author-grouped outer folds (from `splits.parquet`) × inner author-grouped grid search over C and the
bigram-block weight (nested CV). TF-IDF, imputation and scaling are fitted inside each training fold.
This live demo uses metadata + style only so it takes seconds; the full model with bigrams is in section 4."""),
    code("""pipe, grid, names = build_pipeline(dev, ["meta", "style"])
res = run_svm(dev.X, dev.y, dev.groups, estimator=pipe, param_grid=grid if not QUICK else {"svm__C": [0.001, 0.01, 0.1]},
              folds=dev.folds, feature_names=names, purge=True)
print(res.summary())
res.per_fold[["fold", "n_train", "n_test", "balanced_accuracy", "roc_auc"]]"""),
    md("## 4. All experiments (E1–E8)"),
    code("""out = config.results_dir(MODE)
if RUN_EXPERIMENTS or not (out / "summary.json").exists():
    Runner(MODE, quick=QUICK).run()
S = json.loads((out / "summary.json").read_text())
T = lambda name: pd.read_csv(out / "tables" / f"{name}.csv")
if S["overview"]["is_mock"]:
    display(Markdown("> **Mock data**: pipeline check only, not report numbers."))
print("results from", S.get("finished"), "| quick" if S["overview"]["quick"] else "| full grids")"""),
    md("### R1 · Baselines and feature-family ablation (balanced accuracy, mean ± SD over folds)"),
    code("""cols = ["model", "balanced_accuracy_mean", "balanced_accuracy_sd", "roc_auc_mean", "roc_auc_sd"]
display(T("E1_baselines")[[c for c in cols if c in T("E1_baselines")]])
display(T("E2_ablation")[["model", "label"] + cols[1:] + ["params"]])
display(Image(out / "figures" / "E2_ablation.png", width=640))"""),
    code("""display(T("E2_genre_x_family"))
display(Image(out / "figures" / "E2_genre_x_family.png", width=700))"""),
    md("### R1 · What does each family add? Same folds and books, author bootstrap interval"),
    code("""display(T("E2_paired")) if (out / "tables" / "E2_paired.csv").exists() else print("not available for this run")
if (out / "tables" / "E2_grid_check.csv").exists():
    print("Same models with a wider tuning grid (check only; the main results keep the original grid)")
    display(T("E2_grid_check")[["model", "main_run", "balanced_accuracy_mean", "balanced_accuracy_sd"]])"""),
    md("""### R1 · Both labels side by side
Two answers to "what does popular mean": `full` = the group's success category (all books), `full_downloads` = top vs
bottom quartile of downloads within genre (only the two ends). Both are reported; chance is 0.5."""),
    code("""both = {}
for m in ("full", "full_downloads"):
    f = config.results_dir(m) / "tables" / "E2_ablation.csv"
    if f.exists():
        t = pd.read_csv(f).set_index("model")
        both[m] = t["balanced_accuracy_mean"].map("{:.3f}".format) + " ± " + t["balanced_accuracy_sd"].map("{:.3f}".format)
pd.DataFrame(both)"""),
    md("""### R1 · One model per genre, or one for all genres?
Same metadata + style SVM and same books. *separate* = trained on that genre only, *pooled* = trained on all genres,
*others* = trained on every genre except that one, which shows how much the genres have in common."""),
    code("""for m in ("full", "full_downloads"):
    f = config.results_dir(m) / "tables" / "E10_genre_models.csv"
    if f.exists():
        print(m); display(pd.read_csv(f)[["genre", "n", "separate", "pooled", "others"]])"""),
    md("### R1 · Is it more than chance? Permutation test and threshold-gap curve"),
    code("""p = S["permutation"]
print(f"observed {p['observed_balanced_accuracy']:.3f} vs null {p['null_mean']:.3f} ± {p['null_sd']:.3f}, "
      f"p = {p['p_value']:.4f} ({p['n_permutations']} shuffles; {p['scheme']})")
display(Image(out / "figures" / "E3_permutation.png", width=620))
display(T("E4_threshold_curve")[["threshold", "model", "n_rows", "balanced_accuracy_mean", "balanced_accuracy_sd"]])
display(Image(out / "figures" / "E4_threshold.png", width=620))"""),
    md("### R2 · Which single features go with popularity\nRead the sign and its stability across folds, not the size: correlated features share weight."),
    code("""display(T("E5_top_meta+style")[["direction", "feature", "mean_weight", "sd_weight", "sign_stability"]])
display(Image(out / "figures" / "E5_weights_meta_style.png", width=660))
display(T("E5_top_bigrams")[["direction", "feature", "mean_weight", "sign_stability"]].head(20))"""),
    md("### R4 · With vs without deduplication · R3 · rules as features · author identity check"),
    code("""for name in ("E6_dedup", "E7_rules", "E8_random_vs_grouped"):
    f = out / "tables" / f"{name}.csv"
    if f.exists():
        print(name); display(T(name)[["model", "balanced_accuracy_mean", "balanced_accuracy_sd", "roc_auc_mean"]])
print(S["dedup"].get("stats", S["dedup"].get("skipped")))
print(S["rules"].get("leakage_note", S["rules"].get("skipped")))"""),
    md("### Failure analysis: the most confident mistakes"),
    code("""T("failure_analysis_top20")"""),
    md("### Report draft (numbers filled in from the latest run)"),
    code("""display(Markdown((out / "report_draft.md").read_text()))"""),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    a = ap.parse_args()
    nb = nbf.v4.new_notebook()
    nb.cells = CELLS
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    path = ROOT / "notebooks" / "P4_svm.ipynb"
    path.parent.mkdir(exist_ok=True)
    if a.execute:
        from nbclient import NotebookClient
        NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(path.parent)}}).execute()
    nbf.write(nb, path)
    print("wrote", path)


if __name__ == "__main__":
    main()
