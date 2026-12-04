"""Join the contract files into one design: X, y, author groups, folds, and named feature blocks.

All feature-family subsets are taken from the *same* rows (labelled books that have every
available feature file), so ablation numbers are comparable with each other.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse

from .contracts import Dataset

META_COLUMNS = ["author_birth", "author_death", "author_unknown", "log_n_words",
                "author_books_in_corpus", "is_anthology"]


@dataclass
class Design:
    X: sparse.csr_matrix          # all blocks side by side
    y: np.ndarray                 # 0/1
    groups: np.ndarray            # author (CV groups)
    folds: np.ndarray             # 1..5 from splits.parquet
    heldout: np.ndarray           # bool
    rows: pd.DataFrame            # one row per X row: book_id, title, author, genre, downloads, label, ...
    blocks: dict[str, np.ndarray] # family -> column indices into X
    names: dict[str, list[str]]   # family -> feature names (same order)
    label_source: str
    threshold: float | None

    @property
    def n(self) -> int:
        return self.X.shape[0]

    def subset(self, mask: np.ndarray) -> "Design":
        idx = np.flatnonzero(mask)
        return Design(self.X[idx], self.y[idx], self.groups[idx], self.folds[idx], self.heldout[idx],
                      self.rows.iloc[idx].reset_index(drop=True), self.blocks, self.names,
                      self.label_source, self.threshold)

    def development(self) -> "Design":
        """Everything except held-out authors (used for all CV experiments)."""
        return self.subset(~self.heldout)


def _labels_from_pct(pct: pd.Series, q: float) -> pd.Series:
    lab = pd.Series(-1, index=pct.index, dtype="int64")
    lab[pct > 1 - q] = 1
    lab[pct <= q] = 0
    return lab


def _label_table(ds: Dataset, source: str, threshold: float | None) -> pd.DataFrame:
    """book_id + label (0/1) for the chosen label source and threshold."""
    if source == "naive":
        lab = ds.labels_naive.copy()
        value_col, key = "downloads", "book_id"
    elif source == "dedup":
        if ds.labels is None:
            raise ValueError("labels.parquet (dedup labels) not available yet")
        lab = ds.labels.rename(columns={"canonical_book_id": "book_id"}).copy()
        value_col, key = "downloads_sum", "book_id"
    elif source == "team":
        if ds.labels_team is None:
            raise ValueError("labels_team.parquet not available")
        lab = ds.labels_team.copy()
        value_col, key = "popularity_score", "book_id"
    else:
        raise ValueError(f"unknown label source {source!r}")

    natural = None if source == "team" else 0.25      # team label = all books, split at the genre mean
    if threshold != natural:
        if "downloads_pct" not in lab.columns:
            # Fallback: percentile within genre over the books listed in the label file. Exact only
            # if P1 also lists the middle half (label -1); otherwise ask P1 for downloads_pct.
            b = ds.books.set_index("book_id")
            vals = lab[value_col] if value_col in lab.columns else lab[key].map(b["downloads"])
            lab["downloads_pct"] = vals.groupby(lab[key].map(b["genre"])).rank(pct=True)
        lab["label"] = _labels_from_pct(lab["downloads_pct"], threshold)
    lab = lab[lab["label"].isin([0, 1])]
    cols = ["book_id", "label"] + (["work_id"] if "work_id" in lab.columns else [])
    return lab[cols].drop_duplicates("book_id")


def meta_features(books: pd.DataFrame) -> pd.DataFrame:
    """Metadata-only baseline features (from books.parquet only; nothing derived from downloads)."""
    b = books.set_index("book_id")
    f = pd.DataFrame(index=b.index)
    f["author_birth"] = pd.to_numeric(b["author_birth"], errors="coerce").astype(float)
    f["author_death"] = pd.to_numeric(b["author_death"], errors="coerce").astype(float)
    f["author_unknown"] = (b["author"].astype(str).str.startswith("unknown_")
                           | f["author_birth"].isna()).astype(float)
    f["log_n_words"] = np.log1p(pd.to_numeric(b["n_words"], errors="coerce").astype(float))
    f["author_books_in_corpus"] = np.log1p(b.groupby("author")["title"].transform("size").astype(float))
    f["is_anthology"] = b["is_anthology"].astype(float)
    genres = sorted(b["genre"].dropna().unique())
    for g in genres:
        f[f"genre={g}"] = (b["genre"] == g).astype(float)
    return f


def default_threshold(label_source: str) -> float | None:
    return None if label_source == "team" else 0.25


def build_design(ds: Dataset, label_source: str = "naive", threshold: float | None | str = "default",
                 require_all_blocks: bool = True) -> Design:
    if threshold == "default":
        threshold = default_threshold(label_source)
    lab = _label_table(ds, label_source, threshold)
    rows = lab.merge(ds.books, on="book_id", how="inner").merge(ds.splits, on="book_id", how="inner")
    if require_all_blocks and ds.style is not None:
        rows = rows[rows["book_id"].isin(ds.style["book_id"])]
    if require_all_blocks and ds.bigrams is not None:
        rows = rows[rows["book_id"].isin(ds.bigrams.book_id)]
    rows = rows.sort_values("book_id").reset_index(drop=True)
    ids = rows["book_id"].to_numpy()

    mats, blocks, names = [], {}, {}
    col = 0

    meta = meta_features(ds.books).loc[ids]
    genre_cols = [c for c in meta.columns if c.startswith("genre=")]
    meta = meta[[c for c in META_COLUMNS if c in meta.columns] + genre_cols]
    meta = meta.loc[:, meta.notna().any()]          # drop all-NaN columns
    mats.append(sparse.csr_matrix(meta.to_numpy(dtype=float)))
    blocks["meta"] = np.arange(col, col + meta.shape[1]); names["meta"] = list(meta.columns); col += meta.shape[1]

    if ds.style is not None:
        st = ds.style.set_index("book_id").loc[ids]
        st = st.select_dtypes("number").drop(columns=[c for c in st.columns if c.startswith("meta_")   # P3 bookkeeping
                                                      or c in ("n_sentences_total", "n_sentences_sampled")])
        st = st.loc[:, st.notna().any() & (st.nunique(dropna=True) > 1)]   # drop constant columns
        mats.append(sparse.csr_matrix(st.to_numpy(dtype=float)))
        blocks["style"] = np.arange(col, col + st.shape[1]); names["style"] = list(st.columns); col += st.shape[1]

    if ds.bigrams is not None:
        pos = pd.Series(np.arange(len(ds.bigrams.book_id)), index=ds.bigrams.book_id)
        B = ds.bigrams.matrix[pos.loc[ids].to_numpy()].astype(float)
        keep = np.flatnonzero(np.asarray((B > 0).sum(axis=0)).ravel() > 0)
        B = B[:, keep]
        mats.append(B.tocsr())
        blocks["bigrams"] = np.arange(col, col + B.shape[1])
        names["bigrams"] = [ds.bigrams.vocab[i] for i in keep]
        col += B.shape[1]

    X = sparse.hstack(mats, format="csr")
    rows["label"] = rows["label"].astype(int)
    return Design(
        X=X, y=rows["label"].to_numpy(), groups=rows["author"].astype(str).to_numpy(),
        folds=rows["fold"].to_numpy(dtype=int), heldout=rows["heldout"].to_numpy(dtype=bool),
        rows=rows[["book_id", "title", "author", "genre", "downloads", "label", "fold", "heldout"]
                  + (["work_id"] if "work_id" in rows.columns else [])],
        blocks=blocks, names=names, label_source=label_source, threshold=threshold,
    )
