import numpy as np
import pytest
from scipy import sparse

from p4svm import run_svm
from p4svm.model import FAMILY_SETS, available_sets, build_pipeline
from p4svm.transformers import BlockWeight, Densify, RuleFeatures


def test_run_svm_finds_planted_signal(design):
    dev = design.development()
    pipe, grid, names = build_pipeline(dev, ["meta", "style", "bigrams"])
    res = run_svm(dev.X, dev.y, dev.groups, estimator=pipe, param_grid={"svm__C": [0.1]},
                  folds=dev.folds, feature_names=names, n_jobs=1)
    assert res.metrics["balanced_accuracy"]["mean"] > 0.75
    top = res.weights().head(3)["feature"].tolist()
    assert "style:signal_style" in top or "bigram:signal bigram" in top
    sig = res.weights().set_index("feature").loc["style:signal_style"]
    assert sig["mean_weight"] > 0 and sig["sign_stability"] == 1.0


def test_shuffled_labels_give_chance(design):
    """Leakage guard: with labels unrelated to X, grouped CV must not beat chance."""
    dev = design.development()
    rng = np.random.default_rng(1)
    scores = []
    for _ in range(5):
        y = rng.permutation(dev.y)
        pipe, _, names = build_pipeline(dev, ["meta", "style", "bigrams"])
        res = run_svm(dev.X, y, dev.groups, estimator=pipe, param_grid={"svm__C": [0.1]},
                      folds=dev.folds, feature_names=names, n_jobs=1)
        scores.append(res.metrics["balanced_accuracy"]["mean"])
    assert abs(np.mean(scores) - 0.5) < 0.08


def test_no_author_in_train_and_test(design):
    dev = design.development()
    seen = []
    pipe, _, names = build_pipeline(dev, ["style"])
    res = run_svm(dev.X, dev.y, dev.groups, estimator=pipe, param_grid={"svm__C": [1.0]},
                  folds=dev.folds, feature_names=names, n_jobs=1)
    for k in res.per_fold["fold"]:
        test = dev.folds == k
        seen.append(set(dev.groups[test]) & set(dev.groups[~test]))
    assert all(not s for s in seen)
    assert len(res.oof) == dev.n and res.oof["index"].is_unique


def test_leaky_folds_raise():
    X = np.random.default_rng(0).normal(size=(20, 3))
    y = np.array([0, 1] * 10)
    groups = np.array(["a"] * 10 + ["b"] * 10)
    folds = np.array([1, 2] * 10)            # author 'a' in both folds
    with pytest.raises(AssertionError, match="leakage"):
        run_svm(X, y, groups, folds=folds, param_grid={"svm__C": [1.0]}, n_jobs=1)


def test_nested_tuning_records_params(design):
    dev = design.development()
    pipe, grid, names = build_pipeline(dev, ["meta", "style", "bigrams"])
    assert "prep__bigrams__w__weight" in grid and len(grid["svm__C"]) > 1
    res = run_svm(dev.X, dev.y, dev.groups, estimator=pipe,
                  param_grid={"svm__C": [0.01, 1.0], "prep__bigrams__w__weight": grid["prep__bigrams__w__weight"][:2]},
                  folds=dev.folds, feature_names=names, n_jobs=1)
    assert len(res.best_params) == len(res.per_fold) == 5
    assert all("svm__C" in p for p in res.best_params)
    assert set(res.most_common_params()) == {"svm__C", "prep__bigrams__w__weight"}


def test_default_estimator_on_plain_arrays():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5))
    y = (X[:, 0] + 0.3 * rng.normal(size=200) > 0).astype(int)
    res = run_svm(X, y, rng.integers(0, 40, 200), n_jobs=1)
    assert res.metrics["accuracy"]["mean"] > 0.85
    assert "mean" in res.metrics["roc_auc"] and len(res.feature_names) == 5
    assert "±" in res.summary()


def test_text_pipeline_aligns_weights_across_folds():
    """Different vocabularies per fold (vectoriser inside CV) must still give one weight table."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import Pipeline
    from sklearn.svm import LinearSVC
    rng = np.random.default_rng(0)
    words = [f"w{i}" for i in range(60)]
    docs, y = [], []
    for i in range(120):
        lab = i % 2
        toks = list(rng.choice(words, 30)) + (["good"] * 3 if lab else ["bad"] * 3)
        docs.append(" ".join(toks)); y.append(lab)
    pipe = Pipeline([("tfidf", TfidfVectorizer()), ("svm", LinearSVC())])
    res = run_svm(np.array(docs, dtype=object), np.array(y), rng.integers(0, 30, 120),
                  estimator=pipe, param_grid={"svm__C": [1.0]}, n_jobs=1)
    w = res.weights().set_index("feature")
    assert w.loc["good", "mean_weight"] > 0 > w.loc["bad", "mean_weight"]


def test_rule_features_fit_on_train_only():
    rules = [{"id": "r1", "antecedent": [{"feature": "a", "bin": 4}], "consequent": "popular"}]
    Xtr = np.arange(100, dtype=float).reshape(-1, 1)
    t = RuleFeatures(rules, ["a"]).fit(Xtr)
    assert np.allclose(t.edges_["a"], np.quantile(Xtr[:, 0], [0.25, 0.5, 0.75]))
    out = t.transform(np.array([[0.0], [80.0], [1000.0], [np.nan]]))
    assert out[:, 0].tolist() == [0, 1, 1, 0]
    assert t.get_feature_names_out()[0].startswith("r1[a:Q4")


def test_rule_features_reject_unknown_feature():
    rules = [{"antecedent": [{"feature": "missing", "bin": 1}], "consequent": "popular"}]
    with pytest.raises(ValueError, match="not in the design"):
        RuleFeatures(rules, ["a"]).fit(np.zeros((4, 1)))


def test_densify_and_blockweight():
    S = sparse.csr_matrix(np.eye(3))
    assert isinstance(Densify().fit_transform(S), np.ndarray)
    assert (BlockWeight(2.0).fit_transform(S).toarray() == 2 * np.eye(3)).all()


def test_pipeline_with_rules_names_match(design, dataset):
    dev = design.development()
    pipe, _, names = build_pipeline(dev, ["meta", "style", "bigrams", "rules"], rules=dataset.rules["rules"])
    pipe.set_params(svm__C=0.1)
    pipe.fit(dev.X, dev.y)
    assert pipe.named_steps["svm"].coef_.shape[1] == len(names)
    assert sum(n.startswith("rule:") for n in names) == 2


def test_available_sets(design):
    sets = available_sets(design)
    assert set(sets) == set(FAMILY_SETS)
    assert available_sets(design, with_rules=True) == {"all+rules": ["meta", "style", "bigrams", "rules"]}


def test_purge_drops_shared_authors_from_training():
    X = np.random.default_rng(0).normal(size=(40, 3))
    y = np.array([0, 1] * 20)
    groups = np.array([f"a{i}" for i in range(40)])
    folds = np.repeat([1, 2], 20)
    groups[0] = groups[39]                   # one author in both folds
    res = run_svm(X, y, groups, folds=folds, param_grid={"svm__C": [1.0]}, n_jobs=1, purge=True)
    assert res.per_fold["n_test"].tolist() == [20, 20]
    assert res.per_fold["n_train"].tolist() == [19, 19]
