"""Every P4 experiment, run in order, writing tables / figures / summary.json to results/<mode>/.

    E0  data overview + contract check
    E1  baselines: chance, majority, stratified-random, metadata-only            -> R1
    E2  ablation: feature families alone / together / all-minus-X, per genre      -> R1 (main table)
    E3  permutation test on the primary model (labels shuffled within genre)      -> R1
    E4  threshold-gap curve: top/bottom 10 / 20 / 25 %                             -> R1
    E5  weights + sign stability across folds                                      -> R2
    E6  with vs without dedup (labels_naive vs labels)                             -> R4
    E7  + P5's rules as extra 0/1 features                                         -> R3
    E8  random CV vs author-grouped CV (how much "style" is author identity)       -> discussion
    E9  single final evaluation on held-out authors -- separate, locked: run_final()

Held-out authors are excluded from E1-E8 (Design #7). The primary model ("all") is declared
before looking at results, so the headline number is not the best of many configurations.
"""
from __future__ import annotations

import json
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.dummy import DummyClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GridSearchCV, GroupKFold

from . import config
from .contracts import Dataset, load_dataset, validate_dir
from .cv import SVMResult, run_svm, score_on_folds, transformed_folds
from .design import Design, build_design
from .model import ABLATION_LABELS, available_sets, build_pipeline


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, float) and np.isnan(o):
        return None
    raise TypeError(type(o))


def _clean(obj):
    """Recursively replace NaN with None so summary.json is valid JSON for the browser."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, float) and np.isnan(obj):
        return None
    if isinstance(obj, (np.floating,)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def bootstrap_ci(y, pred, groups=None, n: int = 1000, seed: int = config.SEED, metric=balanced_accuracy_score):
    """95% CI of a metric by resampling authors (cluster bootstrap) or rows."""
    rng = np.random.default_rng(seed)
    y, pred = np.asarray(y), np.asarray(pred)
    if groups is None:
        groups = np.arange(len(y))
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    idx_by = {g: np.flatnonzero(groups == g) for g in uniq}
    vals = []
    for _ in range(n):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by[g] for g in pick])
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(metric(y[idx], pred[idx]))
    if not vals:
        return (np.nan, np.nan)
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


# (name, smaller feature set, larger feature set): what does the added family buy?
PAIRS = [("style, given meta", "meta", "meta+style"),
         ("bigrams, given meta", "meta", "meta+bigrams"),
         ("style, given meta+bigrams", "meta+bigrams", "all"),
         ("bigrams, given meta+style", "meta+style", "all")]


def paired_table(results: dict, groups, n_boot: int = 1000, seed: int = config.SEED) -> pd.DataFrame:
    """Same folds, same books: difference in balanced accuracy when a feature family is added.
    The interval resamples authors and uses the pooled out-of-fold predictions."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(np.asarray(groups), return_inverse=True)
    rows = []
    for name, small, big in PAIRS:
        if small not in results or big not in results:
            continue
        a, b = results[small], results[big]
        d = (b.per_fold.set_index("fold")["balanced_accuracy"] - a.per_fold.set_index("fold")["balanced_accuracy"])
        oa, ob = a.oof.set_index("index").sort_index(), b.oof.set_index("index").sort_index()
        y, gi = oa["y"].to_numpy(), inv[oa.index.to_numpy()]
        pa, pb = oa["pred"].to_numpy(), ob.loc[oa.index, "pred"].to_numpy()

        def bal(pred, w):
            return np.mean([np.average(pred[y == c] == c, weights=w[y == c]) for c in (0, 1)])
        boot = []
        for _ in range(n_boot):
            w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[gi].astype(float)
            if w[y == 0].sum() and w[y == 1].sum():
                boot.append(bal(pb, w) - bal(pa, w))
        rows.append({"added": name, "from": small, "to": big, "diff_mean": float(d.mean()),
                     "diff_sd": float(d.std(ddof=1)) if len(d) > 1 else 0.0,
                     "folds_improved": int((d > 0).sum()), "n_folds": int(len(d)),
                     "ci_low": float(np.percentile(boot, 2.5)), "ci_high": float(np.percentile(boot, 97.5))})
    return pd.DataFrame(rows)


class Runner:
    def __init__(self, mode: str = "sample", quick: bool = False, n_jobs: int = -1,
                 out_dir: Path | None = None, data_dir: Path | None = None, log=None):
        self.mode = mode
        self.quick = quick
        self.n_jobs = n_jobs
        self.data_dir = Path(data_dir) if data_dir else config.data_dir(mode)
        self.label = config.LABEL_SOURCE.get(mode, "naive")
        self.out = Path(out_dir) if out_dir else config.results_dir(mode)
        self.tables = self.out / "tables"
        self.figs = self.out / "figures"
        for d in (self.out, self.tables, self.figs):
            d.mkdir(parents=True, exist_ok=True)
        self._log_file = self.out / "run.log"
        self._external_log = log
        self.summary: dict = {}
        self.results: dict[str, SVMResult] = {}
        self.steps = ["overview", "baselines", "ablation", "permutation", "threshold",
                      "weights", "dedup", "rules", "random_vs_grouped", "predictions", "figures", "report"]

    # ------------------------------------------------------------------ plumbing
    def log(self, msg: str):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        with self._log_file.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        (self._external_log or print)(line)

    def status(self, state: str, step: str = "", done: int = 0, message: str = ""):
        s = {"state": state, "step": step, "steps_done": done, "steps_total": len(self.steps),
             "mode": self.mode, "quick": self.quick, "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
             "message": message, "started": getattr(self, "_started", None)}
        (self.out / "status.json").write_text(json.dumps(s, indent=2))

    def save_table(self, df: pd.DataFrame, name: str, md: bool = True):
        df.to_csv(self.tables / f"{name}.csv", index=False)
        if md:
            (self.tables / f"{name}.md").write_text(df.to_markdown(index=False, floatfmt=".3f"), encoding="utf-8")

    def grid(self, grid: dict) -> dict:
        if not self.quick:
            return grid
        g = dict(grid)
        g["svm__C"] = [0.01, 0.1, 1.0]
        if "prep__bigrams__w__weight" in g:     # keep only the norm-matched base weight
            vals = g["prep__bigrams__w__weight"]
            g["prep__bigrams__w__weight"] = [vals[len(vals) // 2]]
        return g

    def fit_set(self, design: Design, families: list[str], rules=None, groups=None, folds="default") -> SVMResult:
        pipe, grid, names = build_pipeline(design, families, rules=rules)
        return run_svm(design.X, design.y, design.groups if groups is None else groups,
                       estimator=pipe, param_grid=self.grid(grid),
                       folds=design.folds if isinstance(folds, str) else folds,
                       feature_names=names, n_jobs=self.n_jobs, purge=True)

    @staticmethod
    def metric_row(name: str, res: SVMResult, **extra) -> dict:
        row = {"model": name, **extra}
        for m, v in res.metrics.items():
            row[f"{m}_mean"] = v["mean"]
            row[f"{m}_sd"] = v["sd"]
        row["n_folds"] = len(res.per_fold)
        row["n_test_total"] = int(res.per_fold["n_test"].sum())
        return row

    # ------------------------------------------------------------------ steps
    def step_overview(self):
        self.ds: Dataset = load_dataset(self.data_dir)
        self.design = build_design(self.ds, self.label)
        # development rows by authors who also sit in the held-out set (spelling variants) are dropped
        held_authors = set(self.design.groups[self.design.heldout])
        shared = ~self.design.heldout & np.isin(self.design.groups, list(held_authors))
        self.dev = self.design.subset(~self.design.heldout & ~shared)
        held = self.design.subset(self.design.heldout)
        rows = self.dev.rows
        per_genre = (rows.groupby("genre")["label"].agg(n="size", popular="sum").reset_index())
        per_genre["unpopular"] = per_genre["n"] - per_genre["popular"]
        per_genre["n_authors"] = rows.groupby("genre")["author"].nunique().to_numpy()
        per_genre["downloads_median"] = rows.groupby("genre")["downloads"].median().to_numpy()
        self.save_table(per_genre, "data_per_genre")
        self.summary["overview"] = {
            "data_dir": str(self.data_dir), "mode": self.mode, "quick": self.quick,
            "is_mock": self.ds.is_mock, "mock_info": self.ds.info, "available": self.ds.available(),
            "validation": validate_dir(self.data_dir),
            "label_source": self.label, "n_dev_dropped_heldout_authors": int(shared.sum()),
            "n_books_catalog": int(len(self.ds.books)),
            "n_labeled_total": int(self.design.n), "n_dev": int(self.dev.n), "n_heldout": int(held.n),
            "n_authors_dev": int(len(np.unique(self.dev.groups))),
            "label_balance_dev": float(self.dev.y.mean()),
            "features": {k: int(len(v)) for k, v in self.design.blocks.items()},
            "per_genre": per_genre.to_dict(orient="records"),
            "fold_sizes": pd.Series(self.dev.folds).value_counts().sort_index().to_dict(),
        }
        self.log(f"data: {self.dev.n} development rows ({len(np.unique(self.dev.groups))} authors), "
                 f"{held.n} held-out rows; blocks {self.summary['overview']['features']}")

    def step_baselines(self):
        rows = [{"model": "chance (theory)", "accuracy_mean": 0.5, "balanced_accuracy_mean": 0.5,
                 "roc_auc_mean": 0.5}]
        for name, strat in (("majority class", "most_frequent"), ("stratified random", "stratified")):
            res = run_svm(self.dev.X, self.dev.y, self.dev.groups, folds=self.dev.folds,
                          estimator=DummyClassifier(strategy=strat, random_state=config.SEED), param_grid={},
                          purge=True)
            rows.append(self.metric_row(name, res))
        self.baselines = pd.DataFrame(rows)
        self.save_table(self.baselines, "E1_baselines")
        self.summary["baselines"] = self.baselines.to_dict(orient="records")

    def step_ablation(self):
        sets = available_sets(self.dev)
        rows, genre_rows = [], []
        genres = self.dev.rows["genre"].to_numpy()
        for name, fams in sets.items():
            t = time.time()
            res = self.fit_set(self.dev, fams)
            self.results[name] = res
            rows.append(self.metric_row(name, res, families="+".join(fams),
                                        label=ABLATION_LABELS.get(name, name),
                                        params=json.dumps(res.most_common_params())))
            o = res.oof
            g = genres[o["index"].to_numpy()]
            for gen in sorted(np.unique(g)):
                m = g == gen
                lo, hi = bootstrap_ci(o["y"].to_numpy()[m], o["pred"].to_numpy()[m],
                                      self.dev.groups[o["index"].to_numpy()][m], n=300 if self.quick else 1000)
                genre_rows.append({"genre": gen, "model": name, "n": int(m.sum()),
                                   "balanced_accuracy": balanced_accuracy_score(o["y"][m], o["pred"][m])
                                   if len(np.unique(o["y"][m])) == 2 else np.nan,
                                   "ci_low": lo, "ci_high": hi})
            self.log(f"E2 {name:<14} {res.summary()}  ({time.time() - t:.1f}s, params {res.most_common_params()})")
        self.ablation = pd.DataFrame(rows)
        self.save_table(self.ablation, "E2_ablation")
        self.per_genre = pd.DataFrame(genre_rows)
        self.save_table(self.per_genre, "E2_per_genre_long", md=False)
        wide = self.per_genre.pivot(index="genre", columns="model", values="balanced_accuracy")
        wide = wide[[c for c in sets if c in wide.columns]]
        wide.insert(0, "n", self.per_genre.groupby("genre")["n"].first())
        self.save_table(wide.reset_index(), "E2_genre_x_family")
        self.summary["ablation"] = self.ablation.to_dict(orient="records")
        self.summary["per_genre"] = self.per_genre.to_dict(orient="records")
        self.summary["primary_set"] = config.PRIMARY_SET
        self.save_paired()

    def save_paired(self):
        per_fold = pd.concat([r.per_fold.assign(model=n) for n, r in self.results.items()], ignore_index=True)
        self.save_table(per_fold[["model", "fold", "n_train", "n_test", "accuracy", "balanced_accuracy",
                                  "roc_auc", "f1_macro"]], "E2_per_fold", md=False)
        paired = paired_table(self.results, self.dev.groups)
        self.save_table(paired, "E2_paired")
        self.summary["paired"] = paired.to_dict(orient="records")
        return paired

    def step_permutation(self):
        name = config.PRIMARY_SET if config.PRIMARY_SET in self.results else next(iter(self.results))
        params = self.results[name].most_common_params()
        pipe, _, _ = build_pipeline(self.dev, available_sets(self.dev)[name])
        pipe.set_params(**params)
        X, y, g, folds = self.dev.X, self.dev.y, self.dev.groups, self.dev.folds
        cached = transformed_folds(X, y, g, pipe, folds, purge=True)
        observed = score_on_folds(cached, y, pipe[-1])
        genres = self.dev.rows["genre"].to_numpy()
        n_perm = config.N_PERMUTATIONS["quick" if self.quick else "full"]
        rng = np.random.default_rng(config.SEED)
        perms = []
        for _ in range(n_perm):          # shuffle labels within genre: keeps each genre 50/50
            yp = y.copy()
            for gen in np.unique(genres):
                idx = np.flatnonzero(genres == gen)
                yp[idx] = rng.permutation(yp[idx])
            perms.append(yp)
        t = time.time()
        null = Parallel(n_jobs=self.n_jobs)(delayed(score_on_folds)(cached, yp, pipe[-1]) for yp in perms)
        null = np.asarray(null)
        p = (1 + np.sum(null >= observed)) / (1 + len(null))
        self.summary["permutation"] = {
            "model": name, "params": params, "observed_balanced_accuracy": observed,
            "null_mean": float(null.mean()), "null_sd": float(null.std(ddof=1)),
            "null_95th": float(np.percentile(null, 95)), "p_value": float(p), "n_permutations": int(len(null)),
            "null": null.round(4).tolist(),
            "scheme": "labels permuted within genre; folds and hyper-parameters fixed",
        }
        pd.DataFrame({"null_balanced_accuracy": null}).to_csv(self.tables / "E3_permutation_null.csv", index=False)
        self.log(f"E3 permutation: observed {observed:.3f}, null {null.mean():.3f} ± {null.std():.3f}, "
                 f"p = {p:.4f} ({len(null)} perms, {time.time() - t:.0f}s)")

    def step_threshold(self):
        rows = []
        for q in config.THRESHOLDS:
            d = build_design(self.ds, self.label, q)
            d = d.subset(~d.heldout & np.isin(d.groups, self.design.groups[self.design.heldout], invert=True))
            if d.n < 20 or len(np.unique(d.y)) < 2:
                self.log(f"E4 q={q}: only {d.n} rows, skipped")
                continue
            for name in ("meta", "style", config.PRIMARY_SET):
                fams = available_sets(d).get(name)
                if not fams:
                    continue
                res = self.fit_set(d, fams)
                rows.append(self.metric_row(name, res, threshold=q, n_rows=d.n))
            self.log(f"E4 q={q:.2f}: {d.n} rows done")
        self.threshold = pd.DataFrame(rows)
        self.save_table(self.threshold, "E4_threshold_curve")
        self.summary["threshold"] = self.threshold.to_dict(orient="records")

    def step_weights(self):
        out = {}
        for name, label in (("meta+style", "dense"), (config.PRIMARY_SET, "primary")):
            if name not in self.results:
                continue
            w = self.results[name].weights()
            w.to_csv(self.tables / f"E5_weights_{name}.csv", index=False)
            top = self.results[name].top_features(15)
            self.save_table(top, f"E5_top_{name}")
            out[label] = {"model": name, "top": top.to_dict(orient="records")}
            if label == "primary":
                big = w[w["family"] == "bigram"]
                tb = pd.concat([big.nlargest(15, "mean_weight").assign(direction="popular (+)"),
                                big.nsmallest(15, "mean_weight").assign(direction="unpopular (−)")])
                self.save_table(tb, "E5_top_bigrams")
                out["bigrams"] = tb.to_dict(orient="records")
                fam = w.assign(abs_w=w["mean_weight"].abs()).groupby("family")["abs_w"].agg(["sum", "count"])
                fam["share_of_total_abs_weight"] = fam["sum"] / fam["sum"].sum()
                out["family_share"] = fam.reset_index().to_dict(orient="records")
        self.summary["weights"] = out

    def step_dedup(self):
        if self.ds.labels is None:
            self.summary["dedup"] = {"skipped": "labels.parquet not available yet (P2 + P1, Nov 21)"}
            return
        if self.label == "team":
            self.summary["dedup"] = {"skipped": "compared on the downloads label: see the full_downloads run"}
            return
        other = "dedup" if self.label == "naive" else "naive"
        d = build_design(self.ds, other)
        d = d.subset(~d.heldout & np.isin(d.groups, d.groups[d.heldout], invert=True))
        res_o, res_p = self.fit_set(d, available_sets(d)[config.PRIMARY_SET]), self.results[config.PRIMARY_SET]
        (res_n, n_n, res_d, n_d) = ((res_p, self.dev.n, res_o, d.n) if other == "dedup"
                                    else (res_o, d.n, res_p, self.dev.n))
        g = self.ds.edition_groups
        books = self.ds.books.set_index("book_id")
        stats = {}
        if g is not None:
            sizes = g.groupby("work_id")["book_id"].transform("size")
            merged = g[sizes > 1]
            non_canon = merged[merged["book_id"] != merged["canonical_book_id"]]
            stats = {"n_books": int(len(g)), "n_works": int(g["work_id"].nunique()),
                     "n_groups_multi": int(merged["work_id"].nunique()),
                     "n_books_in_multi_groups": int(len(merged)),
                     "n_books_before": int(len(g))}
            if non_canon["book_id"].isin(books.index).all():
                moved = int(books.loc[non_canon["book_id"], "downloads"].sum())
            else:                       # merged editions are no longer listed: use the summed counts
                lab = self.ds.labels.set_index("canonical_book_id")["downloads_sum"]
                moved = int((lab - books["downloads"].reindex(lab.index)).sum())
            stats.update(download_mass_moved=moved, download_mass_moved_share=float(moved / books["downloads"].sum()))
        ln = self.ds.labels_naive.set_index("book_id")["label"]
        ld = self.ds.labels.set_index("canonical_book_id")["label"]
        both = ln.index.intersection(ld.index)
        a, b = ln.loc[both], ld.loc[both]
        stats.update({"labels_compared": int(len(both)),
                      "labels_flipped_0_1": int(((a == 0) & (b == 1)).sum() + ((a == 1) & (b == 0)).sum()),
                      "labels_changed_any": int((a != b).sum())})
        table = pd.DataFrame([self.metric_row("without dedup (labels_naive)", res_n, n_rows=n_n),
                              self.metric_row("with dedup (labels)", res_d, n_rows=n_d)])
        self.save_table(table, "E6_dedup")
        self.summary["dedup"] = {"table": table.to_dict(orient="records"), "stats": stats}
        self.log(f"E6 dedup: naive {res_n.summary()} | dedup {res_d.summary()} | {stats}")

    def step_rules(self):
        rules = (self.ds.rules or {}).get("rules")
        if not rules:
            self.summary["rules"] = {"skipped": "rules.json not available yet (P5, Nov 26)"}
            return
        fams = available_sets(self.dev)[config.PRIMARY_SET] + ["rules"]
        res_r = self.fit_set(self.dev, fams, rules=rules)
        res_p = self.results[config.PRIMARY_SET]
        self.results["all+rules"] = res_r
        diff = res_r.per_fold["balanced_accuracy"].to_numpy() - res_p.per_fold["balanced_accuracy"].to_numpy()
        table = pd.DataFrame([self.metric_row(config.PRIMARY_SET, res_p),
                              self.metric_row(f"{config.PRIMARY_SET} + rules", res_r)])
        self.save_table(table, "E7_rules")
        w = res_r.weights()
        rw = w[w["family"] == "rule"]
        self.save_table(rw, "E7_rule_weights")
        self.summary["rules"] = {"table": table.to_dict(orient="records"),
                                 "paired_fold_diff_mean": float(diff.mean()),
                                 "paired_fold_diff_sd": float(diff.std(ddof=1)) if len(diff) > 1 else 0.0,
                                 "folds_improved": int((diff > 0).sum()), "n_folds": int(len(diff)),
                                 "rule_weights": rw.to_dict(orient="records"),
                                 "n_rules": len(rules), "mock": bool(self.ds.rules.get("mock")),
                                 "leakage_note": ("Rules mined on all development books (incl. each CV test fold) "
                                                  "make this comparison optimistic. Either P5 mines inside each "
                                                  "training fold, or the gain is judged on held-out authors only.")}
        self.log(f"E7 rules: {res_r.summary()}  (fold diff {diff.mean():+.3f})")

    def step_random_vs_grouped(self):
        fams = available_sets(self.dev)[config.PRIMARY_SET]
        res_r = self.fit_set(self.dev, fams, groups=np.arange(self.dev.n), folds=None)
        res_g = self.results[config.PRIMARY_SET]
        authors = pd.Series(self.dev.groups)
        multi = int((authors.value_counts() > 1).sum())
        table = pd.DataFrame([self.metric_row("author-grouped CV", res_g),
                              self.metric_row("random CV (authors may repeat across folds)", res_r)])
        self.save_table(table, "E8_random_vs_grouped")
        self.summary["random_vs_grouped"] = {
            "table": table.to_dict(orient="records"),
            "gap_balanced_accuracy": float(res_r.metrics["balanced_accuracy"]["mean"]
                                           - res_g.metrics["balanced_accuracy"]["mean"]),
            "authors_with_multiple_books": multi, "n_authors": int(authors.nunique())}
        self.log(f"E8 random CV {res_r.summary()}  vs grouped {res_g.summary()}")

    def step_predictions(self):
        res = self.results[config.PRIMARY_SET]
        o = res.oof.set_index("index")
        rows = self.dev.rows.copy()
        rows["score"] = o["score"].reindex(range(len(rows))).to_numpy()
        rows["pred"] = o["pred"].reindex(range(len(rows))).to_numpy()
        rows["cv_fold"] = o["fold"].reindex(range(len(rows))).to_numpy()
        rows["correct"] = rows["pred"] == rows["label"]
        rows["confidence"] = rows["score"].abs()
        rows.to_csv(self.tables / "predictions_primary.csv", index=False)
        wrong = rows[~rows["correct"]].sort_values("confidence", ascending=False).head(20)
        self.save_table(wrong[["book_id", "title", "author", "genre", "downloads", "label", "score"]],
                        "failure_analysis_top20")
        self.summary["failure_analysis"] = wrong.to_dict(orient="records")

    def step_figures(self):
        from . import figures
        figures.make_all(self)

    def step_report(self):
        from . import report
        report.write_draft(self.summary, self.out)

    # ------------------------------------------------------------------ main
    def run(self, only: list[str] | None = None) -> dict:
        self._started = time.strftime("%Y-%m-%d %H:%M:%S")
        self._log_file.write_text("")
        self.log(f"P4 run: mode={self.mode} quick={self.quick} data={self.data_dir}")
        t0 = time.time()
        steps = self.steps if not only else ["overview"] + [s for s in self.steps if s in only and s != "overview"]
        try:
            for i, step in enumerate(steps):
                self.status("running", step, i)
                t = time.time()
                getattr(self, f"step_{step}")()
                self.summary.setdefault("timings", {})[step] = round(time.time() - t, 2)
                self._write_summary()
            self.summary["seconds_total"] = round(time.time() - t0, 1)
            self.summary["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
            self._write_summary()
            self.status("done", "", len(steps), f"finished in {self.summary['seconds_total']}s")
            self.log(f"done in {self.summary['seconds_total']}s -> {self.out}")
        except Exception as e:
            self.status("error", step, i, f"{type(e).__name__}: {e}")
            self.log("ERROR\n" + traceback.format_exc())
            raise
        return self.summary

    def _write_summary(self):
        (self.out / "summary.json").write_text(json.dumps(_clean(self.summary), indent=2, default=_jsonable),
                                               encoding="utf-8")


def run_all(mode: str = "sample", quick: bool = False, n_jobs: int = -1, out_dir=None, data_dir=None) -> dict:
    return Runner(mode, quick, n_jobs, out_dir, data_dir).run()


# ---------------------------------------------------------------------- E9: held-out authors, once
def run_final(mode: str = "sample", force: bool = False, out_dir=None, data_dir=None, n_jobs: int = -1) -> dict:
    """Train the primary model on all development authors (C tuned by grouped CV), then score
    the held-out authors ONCE. A lock file stops accidental re-runs (Design #7: used once)."""
    out = Path(out_dir) if out_dir else config.results_dir(mode)
    out.mkdir(parents=True, exist_ok=True)
    lock = out / "HELDOUT_LOCK.json"
    if lock.exists() and not force:
        raise RuntimeError(f"held-out evaluation already run on {json.loads(lock.read_text())['run_at']}; "
                           f"it must be used once. Pass force=True only if the data itself changed.")
    ds = load_dataset(Path(data_dir) if data_dir else config.data_dir(mode))
    label = config.LABEL_SOURCE.get(mode) if mode != "sample" else None
    label = label or ("naive" if ds.labels is None else "dedup")
    design = build_design(ds, label)
    held = design.subset(design.heldout)
    dev = design.subset(~design.heldout & np.isin(design.groups, held.groups, invert=True))
    if held.n == 0 or len(np.unique(held.y)) < 2:
        raise RuntimeError("no usable held-out rows")
    fams = available_sets(dev)[config.PRIMARY_SET]
    pipe, grid, names = build_pipeline(dev, fams)
    gs = GridSearchCV(pipe, grid, cv=GroupKFold(n_splits=min(5, len(np.unique(dev.groups)))),
                      scoring="balanced_accuracy", n_jobs=n_jobs)
    gs.fit(dev.X, dev.y, groups=dev.groups)
    from sklearn.metrics import accuracy_score, roc_auc_score
    pred = gs.predict(held.X)
    score = gs.decision_function(held.X)
    lo, hi = bootstrap_ci(held.y, pred, held.groups)
    result = {
        "run_at": time.strftime("%Y-%m-%d %H:%M:%S"), "mode": mode, "label_source": design.label_source,
        "model": config.PRIMARY_SET, "best_params": gs.best_params_, "inner_cv_score": float(gs.best_score_),
        "n_train": int(dev.n), "n_heldout": int(held.n), "n_heldout_authors": int(len(np.unique(held.groups))),
        "accuracy": float(accuracy_score(held.y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(held.y, pred)),
        "balanced_accuracy_ci95": [lo, hi], "roc_auc": float(roc_auc_score(held.y, score)),
        "ci_method": "cluster bootstrap over held-out authors, 1000 resamples",
    }
    (out / "heldout.json").write_text(json.dumps(_clean(result), indent=2, default=_jsonable))
    lock.write_text(json.dumps({"run_at": result["run_at"]}))
    return result
