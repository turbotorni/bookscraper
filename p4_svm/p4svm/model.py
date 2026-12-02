"""The P4 model: per-family preprocessing + a linear SVM, as ONE sklearn Pipeline.

Because imputation, scaling, TF-IDF and rule binning all live inside the pipeline, every one of
them is re-fitted on each training fold. That is the "no leakage" rule (plan, Design #7).

    meta    -> densify -> median impute -> standardise
    style   -> densify -> median impute -> standardise
    bigrams -> TF-IDF (sublinear tf, L2 rows) -> block weight (tuned)
    rules   -> densify -> quartile bins fitted on the fold -> 0/1 per rule -> standardise
                            |
                    LinearSVC (hinge loss, L2 penalty, class_weight=balanced)
"""
from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from . import config
from .design import Design
from .transformers import BlockWeight, Densify, RuleFeatures, rule_name

FAMILY_ORDER = ["meta", "style", "bigrams", "rules"]

# Feature-family sets for the ablation (R1). "all" is the pre-declared primary model.
FAMILY_SETS: dict[str, list[str]] = {
    "meta": ["meta"],
    "style": ["style"],
    "bigrams": ["bigrams"],
    "meta+style": ["meta", "style"],          # = all − bigrams
    "meta+bigrams": ["meta", "bigrams"],      # = all − style
    "style+bigrams": ["style", "bigrams"],    # = all − meta  (text only)
    "all": ["meta", "style", "bigrams"],
}
ABLATION_LABELS = {"meta+style": "all − bigrams", "meta+bigrams": "all − style", "style+bigrams": "all − meta"}


def _dense_block():
    return Pipeline([("dense", Densify()),
                     ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                     ("scale", StandardScaler())])


def available_sets(design: Design, with_rules: bool = False) -> dict[str, list[str]]:
    out = {k: v for k, v in FAMILY_SETS.items() if all(f in design.blocks for f in v)}
    if with_rules:
        out = {f"{k}+rules": v + ["rules"] for k, v in out.items() if k == config.PRIMARY_SET}
    return out


def build_pipeline(design: Design, families: list[str], rules: list[dict] | None = None,
                   C: float = 1.0, bigram_weight: float = 1.0, seed: int = config.SEED):
    """Return (pipeline, param_grid, output_feature_names)."""
    families = [f for f in FAMILY_ORDER if f in families]
    transformers, out_names = [], []
    for fam in families:
        if fam == "rules":
            continue
        if fam not in design.blocks:
            raise ValueError(f"feature family {fam!r} not in this design (have {list(design.blocks)})")
        cols = design.blocks[fam]
        if fam == "bigrams":
            # TF-IDF rows have L2 norm 1, while d standardised dense columns have norm ~sqrt(d).
            # Scale the block to the same norm, then tune a multiplier around it (grid below).
            n_dense = sum(len(design.blocks[f]) for f in families if f in ("meta", "style") and f in design.blocks)
            n_dense += len(rules or []) if "rules" in families else 0
            base = float(np.sqrt(n_dense)) if n_dense else 1.0
            transformers.append(("bigrams", Pipeline([("tfidf", TfidfTransformer(sublinear_tf=True)),
                                                      ("w", BlockWeight(base * bigram_weight))]), cols))
            out_names += [f"bigram:{n}" for n in design.names[fam]]
        else:
            transformers.append((fam, _dense_block(), cols))
            out_names += [f"{fam}:{n}" for n in design.names[fam]]
    if "rules" in families:
        if not rules:
            raise ValueError("family 'rules' requested but no rules given")
        dense_fams = [f for f in ("meta", "style") if f in design.blocks]
        cols = np.concatenate([design.blocks[f] for f in dense_fams])
        dense_names = [n for f in dense_fams for n in design.names[f]]
        transformers.append(("rules", Pipeline([("dense", Densify()),
                                                ("rules", RuleFeatures(rules, dense_names)),
                                                ("scale", StandardScaler())]), cols))
        out_names += [f"rule:{rule_name(r)}" for r in rules]

    pipe = Pipeline([
        ("prep", ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.3)),
        ("svm", LinearSVC(C=C, class_weight="balanced", max_iter=50_000, random_state=seed)),
    ])
    grid = {"svm__C": list(config.C_GRID)}
    if "bigrams" in families and any(f in families for f in ("meta", "style", "rules")):
        base = pipe.named_steps["prep"].transformers[[t[0] for t in transformers].index("bigrams")][1]["w"].weight
        grid["prep__bigrams__w__weight"] = [base * m for m in config.BIGRAM_WEIGHT_GRID]
    return pipe, grid, out_names
