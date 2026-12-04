"""run_svm: features in -> author-grouped, nested cross-validation out.

    result = run_svm(X, y, groups, estimator=pipe, param_grid=grid, folds=folds,
                     feature_names=names)
    print(result.summary())          # accuracy 0.712 ± 0.041 | ...
    result.top_features(15)          # most positive / negative mean weights + sign stability

Outer loop: the folds from splits.parquet (or StratifiedGroupKFold if none are given).
Inner loop: GridSearchCV over param_grid with GroupKFold on the *training* authors only,
so the reported score is not tuned on the test fold (nested CV).
"""
from __future__ import annotations

import warnings
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from . import config

METRICS = ["accuracy", "balanced_accuracy", "roc_auc", "f1_macro"]


@dataclass
class SVMResult:
    per_fold: pd.DataFrame                    # one row per outer fold: metrics, n_train, n_test, best params
    oof: pd.DataFrame                         # one row per sample: index, fold, y, score, pred
    fold_coefs: list[pd.Series]               # per fold: weight per feature name (vocabularies may differ)
    best_params: list[dict] = field(default_factory=list)

    @property
    def coef_table(self) -> pd.DataFrame | None:
        """(n_folds x union of features); a feature absent from a fold's vocabulary counts as 0."""
        if not self.fold_coefs:
            return None
        return pd.concat(self.fold_coefs, axis=1).fillna(0.0).T.reset_index(drop=True)

    @property
    def coefs(self) -> np.ndarray | None:
        t = self.coef_table
        return None if t is None else t.to_numpy()

    @property
    def feature_names(self) -> list[str] | None:
        t = self.coef_table
        return None if t is None else list(t.columns)

    @property
    def metrics(self) -> dict[str, dict[str, float]]:
        return {m: {"mean": float(self.per_fold[m].mean()), "sd": float(self.per_fold[m].std(ddof=1))
                    if len(self.per_fold) > 1 else 0.0} for m in METRICS if m in self.per_fold}

    def summary(self) -> str:
        return " | ".join(f"{m} {v['mean']:.3f} ± {v['sd']:.3f}" for m, v in self.metrics.items())

    def most_common_params(self) -> dict:
        if not self.best_params:
            return {}
        key, _ = Counter(tuple(sorted(p.items())) for p in self.best_params).most_common(1)[0]
        return dict(key)

    def weights(self) -> pd.DataFrame:
        """Mean/SD weight per feature across folds + sign stability (share of folds that agree
        with the sign of the mean). Weights are on standardised / TF-IDF scale, so they are
        comparable within a block; correlated features share weight, hence the stability column."""
        t = self.coef_table
        if t is None:
            raise ValueError("estimator has no linear coefficients")
        C = t.to_numpy()
        mean = C.mean(axis=0)
        sd = C.std(axis=0, ddof=1) if len(C) > 1 else np.zeros_like(mean)
        stab = (np.sign(C) == np.sign(mean)).mean(axis=0)
        names = list(t.columns)
        df = pd.DataFrame({"feature": names, "mean_weight": mean, "sd_weight": sd, "sign_stability": stab})
        df["family"] = df["feature"].str.split(":", n=1).str[0].where(df["feature"].str.contains(":"), "")
        return df.reindex(df["mean_weight"].abs().sort_values(ascending=False).index).reset_index(drop=True)

    def top_features(self, k: int = 15) -> pd.DataFrame:
        w = self.weights()
        pos = w[w["mean_weight"] > 0].nlargest(k, "mean_weight").assign(direction="popular (+)")
        neg = w[w["mean_weight"] < 0].nsmallest(k, "mean_weight").assign(direction="unpopular (−)")
        return pd.concat([pos, neg], ignore_index=True)


def default_estimator(seed: int = config.SEED) -> Pipeline:
    return Pipeline([("svm", LinearSVC(class_weight="balanced", max_iter=50_000, random_state=seed))])


def _purge(train, test, groups, purge):
    """Drop training rows whose author is also in the test fold (name variants the split missed)."""
    return train[~np.isin(groups[train], groups[test])] if purge else train


def _outer_splits(y, groups, folds, n_splits, seed, purge=False):
    groups = np.asarray(groups)
    if folds is not None:
        folds = np.asarray(folds)
        for k in sorted(np.unique(folds)):
            test = np.flatnonzero(folds == k)
            train = np.flatnonzero(folds != k)
            if len(test) and len(train):
                yield int(k), _purge(train, test, groups, purge), test
    else:
        n_groups = len(np.unique(groups))
        cv = StratifiedGroupKFold(n_splits=min(n_splits, n_groups), shuffle=True, random_state=seed)
        for i, (train, test) in enumerate(cv.split(np.zeros(len(y)), y, groups), start=1):
            yield i, train, test


def _final_step(est):
    return est.steps[-1][1] if isinstance(est, Pipeline) else est


def _names_out(est, fallback):
    if fallback is not None:
        return list(fallback)
    if isinstance(est, Pipeline) and len(est.steps) > 1:
        try:
            return list(est[:-1].get_feature_names_out())
        except Exception:  # noqa: BLE001
            return None
    return None


def run_svm(X, y, groups, *, estimator=None, param_grid=None, folds=None, feature_names=None,
            n_splits: int = 5, inner_splits: int = config.INNER_SPLITS, scoring: str = "balanced_accuracy",
            seed: int = config.SEED, n_jobs: int = -1, verbose: bool = False, purge: bool = False) -> SVMResult:
    """Author-grouped nested CV for a (linear) classifier.

    X : array-like / sparse matrix / array of strings (anything the estimator accepts), n rows
    y : 0/1 labels;  groups : author per row (no author is ever in both train and test)
    folds : optional fold id per row (from splits.parquet); otherwise StratifiedGroupKFold
    param_grid : dict for GridSearchCV (inner CV); None or single combination = no tuning
    feature_names : names of the estimator's *output* features (for weights); if None they
                    are taken from estimator[:-1].get_feature_names_out() when possible
    """
    y = np.asarray(y).astype(int)
    groups = np.asarray(groups)
    if len(np.unique(y)) != 2:
        raise ValueError("run_svm expects a binary label")
    est0 = estimator if estimator is not None else default_estimator(seed)
    if param_grid is None and estimator is None:
        param_grid = {"svm__C": list(config.C_GRID)}
    tune = bool(param_grid) and np.prod([len(v) for v in param_grid.values()]) > 1

    rows, oof, fold_coefs, best = [], [], [], []
    idx_all = np.arange(len(y))
    for k, train, test in _outer_splits(y, groups, folds, n_splits, seed, purge):
        overlap = set(groups[train]) & set(groups[test])
        if overlap:
            raise AssertionError(f"author leakage in fold {k}: {sorted(overlap)[:3]}")
        Xtr = X[train]
        Xte = X[test]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            if tune:
                n_inner = min(inner_splits, len(np.unique(groups[train])))
                gs = GridSearchCV(clone(est0), param_grid, cv=GroupKFold(n_splits=n_inner),
                                  scoring=scoring, n_jobs=n_jobs, refit=True, error_score="raise")
                gs.fit(Xtr, y[train], groups=groups[train])
                model, params = gs.best_estimator_, gs.best_params_
            else:
                model = clone(est0)
                if param_grid:
                    model.set_params(**{p: v[0] for p, v in param_grid.items()})
                model.fit(Xtr, y[train])
                params = {p: v[0] for p, v in (param_grid or {}).items()}
        score = model.decision_function(Xte) if hasattr(model, "decision_function") else model.predict_proba(Xte)[:, 1]
        pred = model.predict(Xte)
        yt = y[test]
        r = {"fold": k, "n_train": len(train), "n_test": len(test),
             "accuracy": accuracy_score(yt, pred), "balanced_accuracy": balanced_accuracy_score(yt, pred),
             "f1_macro": f1_score(yt, pred, average="macro"),
             "roc_auc": roc_auc_score(yt, score) if len(np.unique(yt)) == 2 else np.nan,
             **{f"param:{p}": v for p, v in params.items()}}
        rows.append(r)
        best.append(params)
        oof.append(pd.DataFrame({"index": idx_all[test], "fold": k, "y": yt, "score": score, "pred": pred}))
        final = _final_step(model)
        if hasattr(final, "coef_"):
            w = np.asarray(final.coef_).ravel()
            names = _names_out(model, feature_names) or [f"f{i}" for i in range(len(w))]
            if len(names) != len(w):
                raise AssertionError(f"{len(names)} feature names for {len(w)} weights")
            fold_coefs.append(pd.Series(w, index=pd.Index(names, name="feature"), name=k))
        if verbose:
            print(f"  fold {k}: bal.acc {r['balanced_accuracy']:.3f}  params {params}", flush=True)

    return SVMResult(per_fold=pd.DataFrame(rows), oof=pd.concat(oof, ignore_index=True).sort_values("index"),
                     fold_coefs=fold_coefs, best_params=best)


def transformed_folds(X, y, groups, estimator, folds, purge=False, n_splits=5, seed=config.SEED):
    """[(Xtr, Xte, train, test)] with the pipeline's preprocessing fitted on each training fold.
    The preprocessing never looks at y, so one transform serves every label permutation."""
    out = []
    for _, train, test in _outer_splits(y, groups, folds, n_splits, seed, purge):
        prep = clone(estimator[:-1]).fit(X[train])
        out.append((prep.transform(X[train]), prep.transform(X[test]), train, test))
    return out


def score_on_folds(cached, y, svm, metric=balanced_accuracy_score) -> float:
    """Mean outer-fold score with fixed hyper-parameters (used inside the permutation test)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return float(np.mean([metric(y[te], clone(svm).fit(A, y[tr]).predict(B)) for A, B, tr, te in cached]))


def cv_score_fixed(X, y, groups, estimator, folds=None, n_splits=5, seed=config.SEED,
                   metric=balanced_accuracy_score, purge=False) -> float:
    return score_on_folds(transformed_folds(X, y, groups, estimator, folds, purge, n_splits, seed), y,
                          estimator[-1], metric)
