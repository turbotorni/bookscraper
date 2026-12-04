"""Style-only model, as agreed with the group on Dec 2.

Inputs : only P3's 104 stylometric features (no metadata, no word pairs, no downloads).
Answer : popular = T / F. T = top 25% of downloads within the book's category, F = bottom 25%;
         the middle half is left out. Downloads are used only to make this T/F column.
Test   : learn on the training authors (5 author-grouped folds), then score the held-out authors
         ONCE (lock file, like `python -m p4svm final`).

    python scripts/style_only.py              # cross-validation + permutation test + held-out test
    python scripts/style_only.py --cv-only    # everything except the held-out test

Writes results/style_only/: style_dataset.csv, summary.json, tables/, figures/, report_draft.md
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,  # noqa: E402
                             roc_auc_score)
from sklearn.model_selection import GridSearchCV, GroupKFold  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p4svm import build_design, config, load_dataset, run_svm  # noqa: E402
from p4svm.cv import score_on_folds, transformed_folds  # noqa: E402
from p4svm.experiments import bootstrap_ci  # noqa: E402
from p4svm.model import build_pipeline  # noqa: E402

MODE = "style_only"
LABELS = {  # --label -> (mode = results folder, label text)
    "downloads": ("style_only", "popular T = top 25% of downloads within category, F = bottom 25%; middle half left out"),
    "success": ("style_success", "popular T = the group's success_category is successful (popularity score above the category average), F = unsuccessful; all books"),
}
LABEL_METHOD = {
    "style_only": ("T = top 25% of downloads within the book's category, F = bottom 25%; the middle half is left out, so the "
                   "label is computed per category and the categories are then pooled."),
    "style_success": ("the group's success_category, the existing popularity measure: T = popularity score above the "
                      "average of the book's category, F = below; all books are used, and the label is computed per "
                      "category and the categories are then pooled."),
}
FAMILIES = ["style"]
N_PERM = 500
BLUE, ORANGE, GREY = "#2b6cb0", "#dd6b20", "#a0aec0"


def tf(y):
    return np.where(np.asarray(y) == 1, "T", "F")


def write_table(df: pd.DataFrame, out: Path, name: str):
    df.to_csv(out / "tables" / f"{name}.csv", index=False)
    (out / "tables" / f"{name}.md").write_text(df.to_markdown(index=False, floatfmt=".3f"), encoding="utf-8")


def clean_name(f: str) -> str:
    return f.split(":", 1)[1] if ":" in f else f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv-only", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--label", choices=sorted(LABELS), default="downloads")
    a = ap.parse_args()
    global MODE
    MODE = LABELS[a.label][0]
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    out = config.results_dir(MODE)
    for d in (out, out / "tables", out / "figures"):
        d.mkdir(parents=True, exist_ok=True)
    log = lambda m: print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)  # noqa: E731

    ds = load_dataset(config.data_dir(MODE))
    design = build_design(ds, label_source=config.LABEL_SOURCE[MODE])
    held = design.subset(design.heldout)
    dev = design.subset(~design.heldout & np.isin(design.groups, held.groups, invert=True))
    pipe, grid, names = build_pipeline(dev, FAMILIES)
    style_cols = [clean_name(n) for n in names]
    log(f"{dev.n} training books ({len(set(dev.groups))} authors), {held.n} held-out books "
        f"({len(set(held.groups))} authors), {len(names)} style features")

    # 1. the data the model sees: style columns + popular T/F (no downloads column)
    rows = design.rows.reset_index(drop=True)
    keep = rows["heldout"].to_numpy() | np.isin(rows.index, np.flatnonzero(
        ~design.heldout & np.isin(design.groups, held.groups, invert=True)))
    st = ds.style.set_index("book_id")[style_cols]
    data = pd.DataFrame({"book_id": rows["book_id"], "title": rows["title"], "author": rows["author"],
                         "category": rows["genre"], "popular": tf(rows["label"]),
                         "set": np.where(rows["heldout"], "test (held-out authors)", "train"),
                         "fold": np.where(rows["heldout"], 0, rows["fold"])})[keep]
    data = data.join(st, on="book_id")
    data.to_csv(out / "style_dataset.csv", index=False)
    per_cat = (data.groupby(["category", "set"])["popular"].value_counts().unstack(fill_value=0)
               .reset_index().rename(columns={"F": "F (not popular)", "T": "T (popular)"}))
    write_table(per_cat, out, "S0_books_per_category")

    # 2. cross-validation on the training authors (nested: C tuned inside each training part)
    t0 = time.time()
    res = run_svm(dev.X, dev.y, dev.groups, estimator=pipe, param_grid=grid, folds=dev.folds,
                  feature_names=names, purge=True, n_jobs=a.n_jobs)
    log(f"CV: {res.summary()} ({time.time() - t0:.0f}s)")
    pf = res.per_fold.copy()
    write_table(pf, out, "S1_cv_per_fold")
    oof = res.oof.set_index("index")
    cats = dev.rows["genre"].to_numpy()
    cv_cat = []
    for c in sorted(np.unique(cats)):
        i = np.flatnonzero(cats == c)
        o = oof.loc[i]
        cv_cat.append({"category": c, "books": len(i), "T": int(o["y"].sum()),
                       "balanced_accuracy": balanced_accuracy_score(o["y"], o["pred"])
                       if o["y"].nunique() == 2 else np.nan})
    write_table(pd.DataFrame(cv_cat), out, "S2_cv_per_category")

    # 3. permutation test: shuffle T/F within each category 500 times, same folds and C
    params = res.most_common_params()
    pp, _, _ = build_pipeline(dev, FAMILIES)
    pp.set_params(**params)
    cached = transformed_folds(dev.X, dev.y, dev.groups, pp, dev.folds, purge=True)
    observed = score_on_folds(cached, dev.y, pp[-1])
    rng = np.random.default_rng(config.SEED)
    perms = []
    for _ in range(N_PERM):
        yp = dev.y.copy()
        for c in np.unique(cats):
            idx = np.flatnonzero(cats == c)
            yp[idx] = rng.permutation(yp[idx])
        perms.append(yp)
    null = np.asarray(Parallel(n_jobs=a.n_jobs)(delayed(score_on_folds)(cached, yp, pp[-1]) for yp in perms))
    p_value = float((1 + np.sum(null >= observed)) / (1 + len(null)))
    log(f"permutation: observed {observed:.3f}, null {null.mean():.3f} ± {null.std(ddof=1):.3f}, p = {p_value:.4f}")

    # 4. which style features push towards T or F (mean weight over the 5 folds, sign stability)
    w = res.weights()
    w["feature"] = w["feature"].map(clean_name)
    w.to_csv(out / "tables" / "S3_weights_all.csv", index=False)
    top = pd.concat([w[w["mean_weight"] > 0].nlargest(12, "mean_weight").assign(direction="towards T (popular)"),
                     w[w["mean_weight"] < 0].nsmallest(12, "mean_weight").assign(direction="towards F (not popular)")])
    top = top[["direction", "feature", "mean_weight", "sd_weight", "sign_stability"]]
    write_table(top, out, "S3_top_features")

    m = res.metrics
    summary = {
        "mode": MODE, "n_features": len(names), "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
        "inputs": f"{len(names)} stylometric features from P3 only (no metadata, no word pairs, no downloads)",
        "label": next(v[1] for v in LABELS.values() if v[0] == MODE),
        "n_train": int(dev.n), "n_train_authors": int(len(set(dev.groups))), "share_T_train": float(dev.y.mean()),
        "n_heldout": int(held.n), "n_heldout_authors": int(len(set(held.groups))),
        "cv": {k: v for k, v in m.items()}, "cv_params_per_fold": res.best_params,
        "permutation": {"observed": float(observed), "null_mean": float(null.mean()),
                        "null_sd": float(null.std(ddof=1)), "null_95th": float(np.percentile(null, 95)),
                        "p_value": p_value, "n": N_PERM, "params": params,
                        "scheme": "T/F shuffled within category; folds and C fixed"},
        "top_features": top.to_dict(orient="records"),
    }
    pd.DataFrame({"null_balanced_accuracy": null}).to_csv(out / "tables" / "S4_permutation_null.csv", index=False)

    # 5. held-out authors, once
    lock = out / "HELDOUT_LOCK.json"
    if not a.cv_only:
        if lock.exists():
            raise SystemExit(f"held-out test already run ({json.loads(lock.read_text())['run_at']}); not repeating it")
        gs = GridSearchCV(build_pipeline(dev, FAMILIES)[0], grid, cv=GroupKFold(n_splits=5),
                          scoring="balanced_accuracy", n_jobs=a.n_jobs)
        gs.fit(dev.X, dev.y, groups=dev.groups)
        pred, score = gs.predict(held.X), gs.decision_function(held.X)
        lo, hi = bootstrap_ci(held.y, pred, held.groups)
        cm = confusion_matrix(held.y, pred, labels=[1, 0])
        hcat = []
        hc = held.rows["genre"].to_numpy()
        for c in sorted(np.unique(hc)):
            i = np.flatnonzero(hc == c)
            hcat.append({"category": c, "books": len(i), "T": int(held.y[i].sum()),
                         "correct": int((pred[i] == held.y[i]).sum()),
                         "balanced_accuracy": balanced_accuracy_score(held.y[i], pred[i])
                         if len(np.unique(held.y[i])) == 2 else np.nan})
        write_table(pd.DataFrame(hcat), out, "S5_heldout_per_category")
        hp = held.rows[["book_id", "title", "author", "genre"]].reset_index(drop=True).assign(
            popular=tf(held.y), predicted=tf(pred), score=score)
        hp.to_csv(out / "tables" / "S5_heldout_predictions.csv", index=False)
        fw = pd.Series(gs.best_estimator_[-1].coef_.ravel(), index=style_cols)
        summary["heldout"] = {
            "run_at": time.strftime("%Y-%m-%d %H:%M:%S"), "C": gs.best_params_,
            "accuracy": float(accuracy_score(held.y, pred)),
            "balanced_accuracy": float(balanced_accuracy_score(held.y, pred)),
            "balanced_accuracy_ci95": [lo, hi], "roc_auc": float(roc_auc_score(held.y, score)),
            "share_T": float(held.y.mean()),
            "confusion": {"T_predicted_T": int(cm[0, 0]), "T_predicted_F": int(cm[0, 1]),
                          "F_predicted_T": int(cm[1, 0]), "F_predicted_F": int(cm[1, 1])},
            "ci_method": "bootstrap over held-out authors, 1000 resamples",
            "final_model_top_weights_agree_with_cv": float(np.mean(
                np.sign(fw[top["feature"]].to_numpy()) == np.sign(top["mean_weight"].to_numpy()))),
        }
        lock.write_text(json.dumps({"run_at": summary["heldout"]["run_at"]}))
        h = summary["heldout"]
        log(f"HELD-OUT: balanced accuracy {h['balanced_accuracy']:.3f} (95% CI {lo:.3f}-{hi:.3f}), "
            f"accuracy {h['accuracy']:.3f}, ROC AUC {h['roc_auc']:.3f}, {held.n} books")
    elif (out / "summary.json").exists():
        old = json.loads((out / "summary.json").read_text())
        if "heldout" in old:
            summary["heldout"] = old["heldout"]
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    figures(out, summary, pf, null, top)
    report(out, summary)
    log(f"done -> {out}")


def figures(out, s, pf, null, top):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    # scores: 5 folds + held-out
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    labels = [f"fold {int(k)}" for k in pf["fold"]]
    vals = list(pf["balanced_accuracy"])
    cols = [BLUE] * len(vals)
    if "heldout" in s:
        labels.append("held-out\nauthors")
        vals.append(s["heldout"]["balanced_accuracy"])
        cols.append(ORANGE)
    ax.bar(labels, vals, color=cols, width=0.6)
    ax.axhline(0.5, color=GREY, ls="--", lw=1)
    ax.text(-0.45, 0.505, "coin flip = 0.5", ha="left", va="bottom", color="#4a5568", fontsize=8)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.005, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_ylim(0.4, max(vals) + 0.06)
    ax.set_ylabel("balanced accuracy")
    ax.set_title("Style-only model: score on each test part", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "figures" / "S1_scores.png", dpi=160)
    plt.close(fig)
    # permutation
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.hist(null, bins=30, color=GREY)
    ax.axvline(s["permutation"]["observed"], color=BLUE, lw=2)
    ax.text(s["permutation"]["observed"], ax.get_ylim()[1] * 0.9, f"  real T/F: {s['permutation']['observed']:.3f}",
            color=BLUE, fontsize=9)
    ax.set_xlabel("balanced accuracy with T/F shuffled (500 times)")
    ax.set_ylabel("count")
    ax.set_title(f"Is it more than luck? p = {s['permutation']['p_value']:.3f}", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "figures" / "S2_permutation.png", dpi=160)
    plt.close(fig)
    # weights
    t = top.iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 6.2))
    ax.barh(t["feature"], t["mean_weight"], xerr=t["sd_weight"], color=np.where(t["mean_weight"] > 0, BLUE, ORANGE),
            error_kw={"elinewidth": 0.8, "ecolor": "#4a5568"})
    ax.axvline(0, color="#4a5568", lw=0.8)
    ax.set_xlabel("weight: left = towards F, right = towards T\n(bar = mean over 5 folds, line = SD)")
    ax.set_title("Which style features go with popularity", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "figures" / "S3_weights.png", dpi=160)
    plt.close(fig)


def report(out, s):
    cv, p = s["cv"], s["permutation"]
    stable = [r for r in s["top_features"] if r["sign_stability"] == 1.0]
    pos = [r["feature"] for r in stable if r["mean_weight"] > 0][:4]
    neg = [r["feature"] for r in stable if r["mean_weight"] < 0][:4]
    lines = [
        "# P4 report draft: style-only SVM",
        "",
        "## Method",
        f"A linear SVM (hinge loss, L2 penalty, balanced class weights) learns from the {s['n_features']} "
        "stylometric features of P3 only. No metadata, word pairs or downloads are inputs. Popularity is a T/F label: "
        + LABEL_METHOD[s["mode"]] + " Features are imputed and standardised "
        "inside each training fold. We use the group's five author-grouped folds (no author in both training and "
        "test) and tune C in an inner author-grouped search. A separate set of authors is held out and scored once.",
        "",
        "## Results",
        f"On {s['n_train']} training books ({s['n_train_authors']} authors) the model reaches "
        f"{cv['balanced_accuracy']['mean']:.3f} ± {cv['balanced_accuracy']['sd']:.3f} balanced accuracy over the five "
        f"folds (ROC AUC {cv['roc_auc']['mean']:.3f} ± {cv['roc_auc']['sd']:.3f}; 0.5 = chance). Shuffling T/F within "
        f"category 500 times gives {p['null_mean']:.3f} ± {p['null_sd']:.3f}, p = {p['p_value']:.3f}.",
    ]
    if "heldout" in s:
        h = s["heldout"]
        lines.append(f"On the {s['n_heldout']} books of {s['n_heldout_authors']} held-out authors, scored once, "
                     f"balanced accuracy is {h['balanced_accuracy']:.3f} (95% CI {h['balanced_accuracy_ci95'][0]:.3f}–"
                     f"{h['balanced_accuracy_ci95'][1]:.3f}, bootstrap over authors), accuracy {h['accuracy']:.3f}, "
                     f"ROC AUC {h['roc_auc']:.3f}.")
    else:
        lines.append("The held-out authors have not been scored yet.")
    lines += ["",
              f"Largest weights with the same sign in all five folds, towards T: {', '.join(pos)}; towards F: {', '.join(neg)}. "
              "Weights show association, not cause, and correlated features share weight.", ""]
    (out / "report_draft.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
