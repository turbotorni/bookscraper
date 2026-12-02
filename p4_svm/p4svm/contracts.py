"""Data contracts (plan v4, p. 3): schema checks and loading.

Every file P4 reads is listed here with its required columns. Optional files may be missing
(e.g. rules.json before Nov 26); the experiments that need them are then skipped with a note.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

REQUIRED = {
    "books.parquet": {
        "book_id": "int", "title": "str", "author": "str", "author_birth": "num",
        "author_death": "num", "genre": "str", "downloads": "num", "n_words": "num",
        "is_anthology": "bool", "text_path": "str",
    },
    "splits.parquet": {"book_id": "int", "fold": "int", "heldout": "bool"},
    "labels_naive.parquet": {"book_id": "int", "label": "int"},
    "edition_groups.parquet": {"book_id": "int", "work_id": "int", "canonical_book_id": "int"},
    "labels_team.parquet": {"book_id": "int", "label": "int"},
    "labels.parquet": {"work_id": "int", "canonical_book_id": "int", "downloads_sum": "num", "label": "int"},
    "features_style.parquet": {"book_id": "int"},
}
OPTIONAL_FILES = {"labels_team.parquet", "edition_groups.parquet", "labels.parquet", "features_style.parquet",
                  "features_bigrams.npz", "vocab.json", "rules.json"}


class ContractError(ValueError):
    pass


def _kind_ok(series: pd.Series, kind: str) -> bool:
    if kind == "int":
        return pd.api.types.is_integer_dtype(series)
    if kind == "num":
        return pd.api.types.is_numeric_dtype(series)
    if kind == "bool":
        return pd.api.types.is_bool_dtype(series)
    if kind == "str":
        return pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)
    return True


def validate_frame(df: pd.DataFrame, name: str) -> list[str]:
    """Return a list of problems (empty = OK)."""
    problems = []
    for col, kind in REQUIRED.get(name, {}).items():
        if col not in df.columns:
            problems.append(f"{name}: missing column '{col}'")
        elif not _kind_ok(df[col], kind):
            problems.append(f"{name}: column '{col}' should be {kind}, is {df[col].dtype}")
    key = "book_id" if "book_id" in df.columns else None
    if name in ("books.parquet", "splits.parquet", "labels_naive.parquet", "features_style.parquet") and key:
        dup = int(df[key].duplicated().sum())
        if dup:
            problems.append(f"{name}: {dup} duplicated book_id values")
    if name == "splits.parquet" and "fold" in df:
        dev = df.loc[~df["heldout"].astype(bool), "fold"] if "heldout" in df else df["fold"]
        bad = sorted(set(dev.unique()) - {1, 2, 3, 4, 5})        # held-out rows need no fold
        if bad:
            problems.append(f"splits.parquet: fold values outside 1-5: {bad[:5]}")
    if name in ("labels_naive.parquet", "labels.parquet", "labels_team.parquet") and "label" in df:
        bad = sorted(set(df["label"].unique()) - {0, 1, -1})
        if bad:
            problems.append(f"{name}: label values must be 0/1 (or -1 = middle, dropped): {bad[:5]}")
    return problems


@dataclass
class Bigrams:
    matrix: sparse.csr_matrix
    book_id: np.ndarray
    vocab: list[str]


@dataclass
class Dataset:
    directory: Path
    books: pd.DataFrame
    splits: pd.DataFrame
    labels_naive: pd.DataFrame
    edition_groups: pd.DataFrame | None = None
    labels: pd.DataFrame | None = None
    labels_team: pd.DataFrame | None = None
    style: pd.DataFrame | None = None
    bigrams: Bigrams | None = None
    rules: dict | None = None
    info: dict = field(default_factory=dict)

    @property
    def is_mock(self) -> bool:
        return bool(self.info.get("mocked")) or bool((self.rules or {}).get("mock"))

    def available(self) -> dict[str, bool]:
        return {
            "edition_groups": self.edition_groups is not None,
            "labels_dedup": self.labels is not None,
            "style": self.style is not None,
            "bigrams": self.bigrams is not None,
            "rules": bool(self.rules and self.rules.get("rules")),
        }


def load_bigrams(npz_path: Path, vocab_path: Path) -> Bigrams:
    """features_bigrams.npz: CSR parts (data, indices, indptr, shape) + book_id; or a scipy
    save_npz file next to a book_id array. vocab.json: list of bigram strings in column order."""
    z = np.load(npz_path, allow_pickle=False)
    keys = set(z.files)
    if {"data", "indices", "indptr", "shape"} <= keys:
        shape = tuple(int(x) for x in z["shape"])
        m = sparse.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=shape)
    else:
        m = sparse.load_npz(npz_path).tocsr()
    if "book_id" not in keys:
        raise ContractError("features_bigrams.npz must contain a 'book_id' array (row order)")
    vocab = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
    if isinstance(vocab, dict):              # {bigram: column} also accepted
        vocab = [k for k, _ in sorted(vocab.items(), key=lambda kv: kv[1])]
    if m.shape[1] != len(vocab):
        raise ContractError(f"bigram matrix has {m.shape[1]} columns but vocab.json has {len(vocab)}")
    if m.shape[0] != len(z["book_id"]):
        raise ContractError("bigram matrix rows != len(book_id)")
    return Bigrams(m, np.asarray(z["book_id"], dtype=np.int64), list(vocab))


def load_dataset(directory: str | Path, strict: bool = True) -> Dataset:
    d = Path(directory)
    if not d.exists():
        raise FileNotFoundError(f"data directory not found: {d}")

    def read(name, required=True):
        p = d / name
        if not p.exists():
            if required:
                raise FileNotFoundError(f"required contract file missing: {p}")
            return None
        df = pd.read_parquet(p)
        probs = validate_frame(df, name)
        if probs and strict:
            raise ContractError("; ".join(probs))
        return df

    ds = Dataset(
        directory=d,
        books=read("books.parquet"),
        splits=read("splits.parquet"),
        labels_naive=read("labels_naive.parquet"),
        edition_groups=read("edition_groups.parquet", False),
        labels=read("labels.parquet", False),
        labels_team=read("labels_team.parquet", False),
        style=read("features_style.parquet", False),
    )
    if (d / "features_bigrams.npz").exists() and (d / "vocab.json").exists():
        ds.bigrams = load_bigrams(d / "features_bigrams.npz", d / "vocab.json")
    if (d / "rules.json").exists():
        ds.rules = json.loads((d / "rules.json").read_text(encoding="utf-8"))
    for info in ("MOCK_INFO.json", "DATA_INFO.json"):
        if (d / info).exists():
            ds.info = json.loads((d / info).read_text(encoding="utf-8"))
    return ds


def validate_dir(directory: str | Path) -> dict:
    """Human-readable contract report for a directory (used by CLI `validate` and the dashboard)."""
    d = Path(directory)
    report = {"directory": str(d), "files": {}, "ok": True}
    for name in REQUIRED:
        p = d / name
        if not p.exists():
            optional = name in OPTIONAL_FILES
            report["files"][name] = {"present": False, "optional": optional, "problems": []}
            report["ok"] &= optional
            continue
        df = pd.read_parquet(p)
        probs = validate_frame(df, name)
        report["files"][name] = {"present": True, "rows": int(len(df)), "columns": list(df.columns),
                                 "problems": probs}
        report["ok"] &= not probs
    for name in ("features_bigrams.npz", "vocab.json", "rules.json"):
        report["files"][name] = {"present": (d / name).exists(), "optional": True, "problems": []}
    if (d / "features_bigrams.npz").exists() and (d / "vocab.json").exists():
        try:
            b = load_bigrams(d / "features_bigrams.npz", d / "vocab.json")
            report["files"]["features_bigrams.npz"].update(rows=int(b.matrix.shape[0]), columns=int(b.matrix.shape[1]))
        except Exception as e:  # noqa: BLE001 - reported, not raised
            report["files"]["features_bigrams.npz"]["problems"].append(str(e))
            report["ok"] = False
    return report
