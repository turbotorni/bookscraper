"""Starter task 2: the linear SVM pipeline on 20 Newsgroups (two categories).

Done when: it runs end to end and prints mean ± SD accuracy and the top-weighted features,
with folds grouped by author. 20NG has no authors, so every post gets one of ~200 synthetic
"authors" (a fixed random assignment); this exercises exactly the code path used on books.

    python -m p4svm demo-20ng
"""
from __future__ import annotations

import json
import time

import numpy as np
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from . import config
from .cv import run_svm

CATEGORIES = ["alt.atheism", "soc.religion.christian"]


def main(out_dir=None, n_authors: int = 200, quick: bool = False) -> dict:
    t0 = time.time()
    data = fetch_20newsgroups(subset="all", categories=CATEGORIES,
                              remove=("headers", "footers", "quotes"), random_state=config.SEED)
    text = np.array(data.data, dtype=object)
    y = np.asarray(data.target)
    keep = np.array([len(t.split()) >= 5 for t in text])
    text, y = text[keep], y[keep]
    rng = np.random.default_rng(config.SEED)
    groups = rng.integers(0, n_authors, size=len(y))

    # The vectoriser is INSIDE the pipeline: vocabulary and IDF are learnt on training folds only.
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)),
        ("svm", LinearSVC(class_weight="balanced", max_iter=50_000, random_state=config.SEED)),
    ])
    grid = {"svm__C": [0.1, 1.0] if quick else config.C_GRID}
    res = run_svm(text, y, groups, estimator=pipe, param_grid=grid, n_splits=5)

    print(f"\n20 Newsgroups: {CATEGORIES[1]} (1) vs {CATEGORIES[0]} (0) — {len(y)} posts, "
          f"{len(np.unique(groups))} synthetic authors, 5 author-grouped folds, nested C tuning\n")
    for m, v in res.metrics.items():
        print(f"  {m:<18} {v['mean']:.3f} ± {v['sd']:.3f}")
    print("\n  per fold:", ", ".join(f"{a:.3f}" for a in res.per_fold["accuracy"]))
    print("  chosen C per fold:", [p["svm__C"] for p in res.best_params])
    top = res.top_features(12)
    for direction in ("popular (+)", "unpopular (−)"):
        cls = CATEGORIES[1] if "+" in direction else CATEGORIES[0]
        sub = top[top["direction"] == direction]
        print(f"\n  top features -> {cls}:")
        for _, r in sub.iterrows():
            print(f"    {r['mean_weight']:+.3f}  (stable {r['sign_stability']:.0%})  {r['feature']}")
    out = {"categories": CATEGORIES, "n": int(len(y)), "metrics": res.metrics,
           "per_fold": res.per_fold.to_dict(orient="records"),
           "top_features": top.to_dict(orient="records"), "seconds": round(time.time() - t0, 1)}
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "demo_20ng.json").write_text(json.dumps(out, indent=2, default=float))
    print(f"\n  done in {out['seconds']}s")
    return out


if __name__ == "__main__":
    main()
