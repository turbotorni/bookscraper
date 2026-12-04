"""One SVM per genre, one SVM for all genres, or an SVM trained only on the other genres?

    .venv/bin/python scripts/genre_models.py full
    .venv/bin/python scripts/genre_models.py full_downloads

Three ways to train the same metadata + style SVM, scored on the same development books:
  separate  trained and tuned on this genre only (group's folds, no shared authors)
  pooled    trained on all genres together (group's folds, no shared authors)
  others    trained on every genre except this one (authors of this genre removed): what is shared
Writes tables/E10_genre_models.csv|md and "genre_models" in summary.json. Held-out books are not touched.
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GridSearchCV, GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.simplefilter("ignore", ConvergenceWarning)
from p4svm import config  # noqa: E402
from p4svm.cv import run_svm  # noqa: E402
from p4svm.experiments import Runner, bootstrap_ci  # noqa: E402
from p4svm.model import build_pipeline  # noqa: E402

MIN_BOOKS, MIN_CLASS = 60, 10
FAMS = ["meta", "style"]


def boot_diff(y, pa, pb, groups, n=1000, seed=config.SEED):
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)

    def bal(p, w):
        return np.mean([np.average(p[y == c] == c, weights=w[y == c]) for c in (0, 1)])
    out = []
    for _ in range(n):
        w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[inv].astype(float)
        if w[y == 0].sum() and w[y == 1].sum():
            out.append(bal(pb, w) - bal(pa, w))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode")
    ap.add_argument("--n-jobs", type=int, default=2)
    a = ap.parse_args()
    r = Runner(a.mode, n_jobs=a.n_jobs)
    path = r.out / "summary.json"
    r.step_overview()
    d = r.dev
    genre = d.rows["genre"].to_numpy()
    pipe, grid, names = build_pipeline(d, FAMS)
    y, g = d.y, d.groups
    pooled = np.full(d.n, -1)
    res = run_svm(d.X, y, g, estimator=pipe, param_grid=grid, folds=d.folds, feature_names=names,
                  n_jobs=a.n_jobs, purge=True)
    pooled[res.oof["index"].to_numpy()] = res.oof["pred"].to_numpy()
    sep, oth, skipped = np.full(d.n, -1), np.full(d.n, -1), []
    for gen in sorted(np.unique(genre)):
        idx = np.flatnonzero(genre == gen)
        tr = np.flatnonzero((genre != gen) & ~np.isin(g, g[idx]))
        gs = GridSearchCV(pipe, grid, cv=GroupKFold(config.INNER_SPLITS), scoring="balanced_accuracy", n_jobs=a.n_jobs)
        oth[idx] = gs.fit(d.X[tr], y[tr], groups=g[tr]).predict(d.X[idx])
        if len(idx) < MIN_BOOKS or min(np.bincount(y[idx], minlength=2)) < MIN_CLASS:
            skipped.append(gen)
            continue
        s = run_svm(d.X[idx], y[idx], g[idx], estimator=pipe, param_grid=grid, folds=d.folds[idx],
                    feature_names=names, n_jobs=a.n_jobs, purge=True)
        sep[idx[s.oof["index"].to_numpy()]] = s.oof["pred"].to_numpy()
    rows = []

    def add(name, m):
        row = {"genre": name, "n": int(m.sum()), "n_popular": int(y[m].sum()), "n_authors": int(len(np.unique(g[m])))}
        for k, p in (("separate", sep), ("pooled", pooled), ("others", oth)):
            ok = (p[m] >= 0).all()
            row[k] = float(balanced_accuracy_score(y[m], p[m])) if ok else np.nan
            lo, hi = bootstrap_ci(y[m], p[m], g[m]) if ok else (np.nan, np.nan)
            row[f"{k}_ci_low"], row[f"{k}_ci_high"] = lo, hi
        for k, p in (("separate", sep), ("others", oth)):
            if (p[m] >= 0).all():
                row[f"pooled_minus_{k}"] = row["pooled"] - row[k]
                row[f"pooled_minus_{k}_ci_low"], row[f"pooled_minus_{k}_ci_high"] = boot_diff(y[m], p[m], pooled[m], g[m])
        rows.append(row)
    add("ALL GENRES WITH A SEPARATE MODEL", sep >= 0)
    add("ALL GENRES", np.ones(d.n, bool))
    for gen in sorted(np.unique(genre)):
        add(gen, genre == gen)
    t = pd.DataFrame(rows)
    r.save_table(t, "E10_genre_models", md=False)
    show = t[["genre", "n", "separate", "pooled", "others"]]
    (r.tables / "E10_genre_models.md").write_text(show.to_markdown(index=False, floatfmt=".3f"), encoding="utf-8")
    summary = json.loads(path.read_text())
    summary["genre_models"] = {"features": "meta+style", "rows": json.loads(t.to_json(orient="records")),
                               "no_separate_model": skipped, "min_books": MIN_BOOKS}
    path.write_text(json.dumps(summary, indent=2))
    print(t[["genre", "n", "separate", "pooled", "others"]].round(3).to_string())
    print(t.iloc[:2].T.to_string())
    print("no separate model (too few books):", skipped)


if __name__ == "__main__":
    main()
