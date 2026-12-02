import numpy as np
import pandas as pd
import pytest

from p4svm import build_design, load_dataset, validate_dir
from p4svm.contracts import ContractError, validate_frame
from p4svm.design import _labels_from_pct


def test_validate_dir_ok(contract_dir):
    rep = validate_dir(contract_dir)
    assert rep["ok"], rep
    assert rep["files"]["features_bigrams.npz"]["columns"] == 301


def test_missing_required_column_is_reported():
    df = pd.DataFrame({"book_id": [1, 2], "fold": [1, 2]})
    probs = validate_frame(df, "splits.parquet")
    assert any("heldout" in p for p in probs)


def test_bad_fold_and_label_values_are_reported():
    s = pd.DataFrame({"book_id": [1, 2], "fold": [0, 6], "heldout": [False, True]})
    assert any("outside 1-5" in p for p in validate_frame(s, "splits.parquet"))
    lab = pd.DataFrame({"book_id": [1, 2], "label": [0, 2]})
    assert any("0/1" in p for p in validate_frame(lab, "labels_naive.parquet"))


def test_duplicate_book_ids_rejected(tmp_path, contract_dir):
    import shutil
    d = tmp_path / "dup"
    shutil.copytree(contract_dir, d)
    b = pd.read_parquet(d / "books.parquet")
    pd.concat([b, b.head(1)]).to_parquet(d / "books.parquet", index=False)
    with pytest.raises(ContractError):
        load_dataset(d)


def test_minimal_files_load(minimal_contract_dir):
    ds = load_dataset(minimal_contract_dir)
    assert ds.labels is None and ds.rules is None
    assert ds.available() == {"edition_groups": False, "labels_dedup": False, "style": True,
                              "bigrams": True, "rules": False}


def test_design_rows_and_blocks(design, dataset):
    assert set(design.blocks) == {"meta", "style", "bigrams"}
    assert design.X.shape[0] == design.n == len(design.y) == len(design.groups)
    # only 0/1 labels, middle half dropped
    assert set(np.unique(design.y)) == {0, 1}
    assert design.n == int((dataset.labels_naive["label"] >= 0).sum())
    # block columns partition X
    cols = np.concatenate(list(design.blocks.values()))
    assert sorted(cols) == list(range(design.X.shape[1]))
    for fam, idx in design.blocks.items():
        assert len(idx) == len(design.names[fam])
    assert "signal_style" in design.names["style"]
    assert "signal bigram" in design.names["bigrams"]


def test_meta_never_uses_downloads(design):
    assert not any("download" in n for n in design.names["meta"])


def test_development_excludes_heldout(design):
    dev = design.development()
    assert not dev.heldout.any()
    assert set(dev.groups).isdisjoint(set(design.groups[design.heldout]))


def test_threshold_labels_are_nested(dataset):
    d25 = build_design(dataset, "naive", 0.25)
    d10 = build_design(dataset, "naive", 0.10)
    assert d10.n < d25.n
    # top/bottom 10% books are a subset of top/bottom 25% with the same label
    lab25 = dict(zip(d25.rows["book_id"], d25.y))
    assert all(lab25[b] == y for b, y in zip(d10.rows["book_id"], d10.y))


def test_labels_from_pct():
    pct = pd.Series([0.05, 0.2, 0.5, 0.8, 0.95])
    assert _labels_from_pct(pct, 0.25).tolist() == [0, 0, -1, 1, 1]
    assert _labels_from_pct(pct, 0.10).tolist() == [0, -1, -1, -1, 1]


def test_dedup_design_uses_canonical_books(dataset):
    d = build_design(dataset, "dedup", 0.25)
    canon = set(dataset.labels["canonical_book_id"])
    assert set(d.rows["book_id"]) <= canon
    assert d.rows["book_id"].is_unique
