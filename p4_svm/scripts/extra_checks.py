"""Fill in fold-by-fold differences for a finished run, and try a wider tuning grid.

    .venv/bin/python scripts/extra_checks.py full_downloads --wide
    .venv/bin/python scripts/extra_checks.py full

Reads results/<mode>/summary.json, adds "paired" (and "grid_check" with --wide) and rewrites the
report draft. The main run's numbers are not replaced: the refits must reproduce them.
The held-out books are not touched.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p4svm import report  # noqa: E402
from p4svm.cv import run_svm  # noqa: E402
from p4svm.experiments import Runner, paired_table  # noqa: E402
from p4svm.model import available_sets, build_pipeline  # noqa: E402

BASE = ["meta", "meta+style", "meta+bigrams", "all"]
WIDE_C = [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0]
WIDE_W = [0.1, 0.3, 1.0, 3.0, 10.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode")
    ap.add_argument("--wide", action="store_true")
    ap.add_argument("--wide-sets", default="bigrams,meta+style,meta+bigrams,all")
    ap.add_argument("--n-jobs", type=int, default=5)
    a = ap.parse_args()
    r = Runner(a.mode, n_jobs=a.n_jobs)
    path = r.out / "summary.json"
    summary = json.loads(path.read_text())
    r.step_overview()
    sets = available_sets(r.dev)
    old = {x["model"]: x["balanced_accuracy_mean"] for x in summary["ablation"]}
    for name in BASE:
        res = r.fit_set(r.dev, sets[name])
        r.results[name] = res
        new = res.metrics["balanced_accuracy"]["mean"]
        r.log(f"check {name:<14} {new:.4f} (main run {old[name]:.4f})")
        if abs(new - old[name]) > 0.002:
            raise SystemExit(f"{name}: refit {new:.4f} does not reproduce the main run {old[name]:.4f}")
    paired = r.save_paired()
    r.log("paired\n" + paired.to_string(index=False))
    summary = json.loads(path.read_text())
    summary["paired"] = r.summary["paired"]
    path.write_text(json.dumps(summary, indent=2, default=str))
    if a.wide:
        rows, wide = [], {}
        for name in a.wide_sets.split(","):
            pipe, grid, names = build_pipeline(r.dev, sets[name])
            g = dict(grid, svm__C=WIDE_C)
            if "prep__bigrams__w__weight" in g:
                mid = g["prep__bigrams__w__weight"][1]
                g["prep__bigrams__w__weight"] = [mid * m for m in WIDE_W]
            res = wide[name] = run_svm(r.dev.X, r.dev.y, r.dev.groups, estimator=pipe, param_grid=g, folds=r.dev.folds,
                                       feature_names=names, n_jobs=a.n_jobs, purge=True)
            rows.append(r.metric_row(name, res, main_run=old[name],
                                     params_per_fold=json.dumps(res.best_params)))
            r.log(f"wide  {name:<14} {res.summary()} (main grid {old[name]:.4f}) {res.best_params}")
        r.save_table(pd.DataFrame(rows), "E2_grid_check")
        summary = json.loads(path.read_text())
        summary["grid_check"] = rows
        pw = paired_table(wide, r.dev.groups)
        if len(pw):
            r.save_table(pw, "E2_grid_check_paired")
            r.log("paired (wide grid)\n" + pw.to_string(index=False))
            summary["grid_check_paired"] = pw.to_dict(orient="records")
        path.write_text(json.dumps(summary, indent=2, default=str))
    report.write_draft(summary, r.out)


if __name__ == "__main__":
    main()
