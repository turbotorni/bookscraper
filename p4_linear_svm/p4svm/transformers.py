"""Small sklearn transformers used inside the pipeline (so they are fitted per training fold)."""
from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin


class Densify(BaseEstimator, TransformerMixin):
    """Sparse -> dense for the small dense feature blocks (metadata, style)."""

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return X.toarray() if sparse.issparse(X) else np.asarray(X)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None
                          else [f"x{i}" for i in range(self.n_features_in_)], dtype=object)


class BlockWeight(BaseEstimator, TransformerMixin):
    """Multiply a block by a constant. Used to tune how much the (many, small-valued) TF-IDF
    columns count relative to the standardised dense features under the shared L2 penalty."""

    def __init__(self, weight: float = 1.0):
        self.weight = weight

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return X * self.weight

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None
                          else [f"x{i}" for i in range(self.n_features_in_)], dtype=object)


class RuleFeatures(BaseEstimator, TransformerMixin):
    """Turn P5's rules into 0/1 columns.

    A rule's antecedent is a list of items {"feature": name, "bin": 1..4}. Bin edges (quartiles)
    are fitted on the *training fold only*, so no information from test books leaks in.

    Parameters
    ----------
    rules : list of rule dicts (rules.json["rules"])
    feature_names : names of the columns this transformer receives, in order
    """

    def __init__(self, rules=None, feature_names=None, quantiles=(0.25, 0.5, 0.75)):
        self.rules = rules
        self.feature_names = feature_names
        self.quantiles = quantiles

    def fit(self, X, y=None):
        X = X.toarray() if sparse.issparse(X) else np.asarray(X, dtype=float)
        names = list(self.feature_names)
        self.index_ = {n: i for i, n in enumerate(names)}
        needed = sorted({it["feature"] for r in self.rules for it in r["antecedent"]})
        missing = [f for f in needed if f not in self.index_]
        if missing:
            raise ValueError(f"rules use features that are not in the design: {missing}")
        self.edges_ = {f: np.nanquantile(X[:, self.index_[f]], self.quantiles) for f in needed}
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = X.toarray() if sparse.issparse(X) else np.asarray(X, dtype=float)
        out = np.ones((X.shape[0], len(self.rules)), dtype=float)
        for j, r in enumerate(self.rules):
            for it in r["antecedent"]:
                col = X[:, self.index_[it["feature"]]]
                b = np.digitize(col, self.edges_[it["feature"]]) + 1      # 1..4
                out[:, j] *= (b == int(it["bin"])) & ~np.isnan(col)
        return out

    def get_feature_names_out(self, input_features=None):
        return np.asarray([rule_name(r) for r in self.rules], dtype=object)


def rule_name(rule: dict) -> str:
    items = " & ".join(f"{it['feature']}:Q{it['bin']}" for it in rule["antecedent"])
    return f"{rule.get('id', 'rule')}[{items} -> {rule.get('consequent', '?')}]"
