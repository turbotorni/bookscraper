"""A small synthetic dataset in the exact contract format, with a KNOWN signal.

A latent popularity z drives downloads; the style column `signal_style` and the bigram
`signal bigram` are noisy copies of z. Everything else is noise. Tests can then check that
the pipeline finds the signal, ignores noise, and stays at chance when labels are shuffled.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def make_contract_dir(out: Path, n_books: int = 240, n_authors: int = 90, seed: int = 0,
                      signal: float = 1.5, with_optional: bool = True) -> Path:
    rng = np.random.default_rng(seed)
    out = Path(out)
    (out / "texts").mkdir(parents=True, exist_ok=True)
    genres = np.array(["Adventure", "History", "Romance"])
    author_of = rng.integers(0, n_authors, n_books)
    author_genre = rng.integers(0, 3, n_authors)
    z = rng.normal(size=n_books)
    book_id = np.arange(1000, 1000 + n_books)
    books = pd.DataFrame({
        "book_id": book_id.astype("int64"),
        "title": [f"Book {i}" for i in book_id],
        "author": [f"Author {a}" for a in author_of],
        "author_birth": pd.array(1800 + rng.integers(0, 120, n_books), dtype="Int64"),
        "author_death": pd.array(1880 + rng.integers(0, 120, n_books), dtype="Int64"),
        "genre": genres[author_genre[author_of]],
        "downloads": np.round(np.exp(5 + z + 0.3 * rng.normal(size=n_books))).astype("int64"),
        "n_words": rng.integers(20_000, 200_000, n_books).astype("int64"),
        "is_anthology": np.zeros(n_books, dtype=bool),
        "text_path": [f"texts/{i}.txt" for i in book_id],
    })
    books.to_parquet(out / "books.parquet", index=False)

    # author-grouped folds, 15% of authors held out
    authors = np.unique(books["author"])
    rng.shuffle(authors)
    held = set(authors[: int(0.15 * len(authors))])
    fold_of = {a: (i % 5) + 1 for i, a in enumerate(authors)}
    pd.DataFrame({"book_id": book_id, "fold": books["author"].map(fold_of).astype("int64"),
                  "heldout": books["author"].isin(held)}).to_parquet(out / "splits.parquet", index=False)

    pct = books.groupby("genre")["downloads"].rank(pct=True)
    lab = np.where(pct > 0.75, 1, np.where(pct <= 0.25, 0, -1))
    pd.DataFrame({"book_id": book_id, "label": lab.astype("int64"), "downloads_pct": pct}).to_parquet(
        out / "labels_naive.parquet", index=False)

    style = pd.DataFrame({"book_id": book_id, "signal_style": signal * z + rng.normal(size=n_books)})
    for j in range(12):
        style[f"noise_{j}"] = rng.normal(size=n_books)
    style.loc[rng.choice(n_books, 5, replace=False), "noise_0"] = np.nan   # missing values
    style.to_parquet(out / "features_style.parquet", index=False)

    vocab = [f"w{j} w{j + 1}" for j in range(300)] + ["signal bigram"]
    counts = rng.poisson(2.0, size=(n_books, 300))
    sig = rng.poisson(np.exp(1 + 0.8 * signal * z / 1.5))
    M = np.hstack([counts, sig[:, None]]).astype(np.int32)
    from scipy import sparse
    S = sparse.csr_matrix(M)
    np.savez_compressed(out / "features_bigrams.npz", data=S.data, indices=S.indices, indptr=S.indptr,
                        shape=np.array(S.shape), book_id=book_id)
    (out / "vocab.json").write_text(json.dumps(vocab))

    if with_optional:
        # edition groups: pair up 10 books of the same author as two editions of one work
        work = book_id.copy()
        by_author = books.groupby("author")["book_id"].apply(list)
        merged = 0
        for ids in by_author:
            if len(ids) >= 2 and merged < 10:
                work[np.searchsorted(book_id, ids[1])] = ids[0]
                merged += 1
        g = pd.DataFrame({"book_id": book_id, "work_id": work.astype("int64")})
        canon = g.merge(books[["book_id", "downloads"]]).sort_values("downloads", ascending=False) \
                 .groupby("work_id")["book_id"].first()
        g["canonical_book_id"] = g["work_id"].map(canon).astype("int64")
        g.to_parquet(out / "edition_groups.parquet", index=False)
        w = g.merge(books[["book_id", "downloads", "genre"]]).groupby(["work_id", "canonical_book_id"]) \
             .agg(downloads_sum=("downloads", "sum"), genre=("genre", "first")).reset_index()
        w["downloads_pct"] = w.groupby("genre")["downloads_sum"].rank(pct=True)
        w["label"] = np.where(w["downloads_pct"] > 0.75, 1, np.where(w["downloads_pct"] <= 0.25, 0, -1)).astype("int64")
        w[["work_id", "canonical_book_id", "downloads_sum", "label", "downloads_pct"]].to_parquet(
            out / "labels.parquet", index=False)
        rules = {"version": 1, "mock": True, "rules": [
            {"id": "r1", "antecedent": [{"feature": "signal_style", "bin": 4}], "consequent": "popular"},
            {"id": "r2", "antecedent": [{"feature": "signal_style", "bin": 1}, {"feature": "noise_1", "bin": 2}],
             "consequent": "unpopular"}]}
        (out / "rules.json").write_text(json.dumps(rules))
    return out
