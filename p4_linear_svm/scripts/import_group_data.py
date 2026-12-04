"""Turn the group's Drive files into P4's contract files (03_data/full).

    .venv/bin/python scripts/import_group_data.py

Input  (03_data/group_drive): out/ (P3's features, labels and slices), splits_fixed.parquet,
       deduplicated_final_data_categorized.jsonl.gz (one record per work), and
       03_data/catalog/pg_catalog.csv for author birth/death years.
Output (03_data/full): books, splits, labels_team, labels_naive, labels, edition_groups,
       features_style, features_bigrams, vocab, DATA_INFO.json

Three label files are written:
  labels_team   the group's success_category (popularity_score above the genre mean)
  labels_naive  plan v4: top/bottom quartile of downloads within genre, one Gutenberg record
  labels        the same after P2's dedup (downloads summed over editions)
"""
from __future__ import annotations

import gzip
import json
import re
import shutil
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[3]
SRC, OUT = ROOT / "03_data/group_drive", ROOT / "03_data/full"
ANON = {"", "anonymous", "various", "unknown", "none", "nan"}
ANTHOLOGY = re.compile(r"\b(?:anthology|collected works|complete works|works of|short stories|collection|"
                       r"selected (?:poems|stories|works))\b", re.I)


def author_key(name) -> str:
    """Same person, same key: no accents, years, roles, bracketed names or punctuation."""
    s = unicodedata.normalize("NFKD", str(name or "").split(";")[0]).encode("ascii", "ignore").decode()
    s = re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", s)
    s = re.sub(r",?\s*\d{3,4}\??\s*(BCE)?\s*-.*$|,?\s*-\d{3,4}.*$", "", s)
    return re.sub(r"\s+", " ", re.sub(r"[^a-z ]", " ", s.lower())).strip()


def years(a):
    m = re.search(r"(\d{3,4})\??( BCE)?-(?:(\d{3,4})\??( BCE)?)?", str(a).split(";")[0]) if isinstance(a, str) else None
    if not m:
        return np.nan, np.nan
    b = float(m[1]) * (-1 if m[2] else 1)
    return b, (float(m[3]) * (-1 if m[4] else 1) if m[3] else np.nan)


def load_records(path: Path) -> pd.DataFrame:
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            rows.append({"book_id": int(r["gutenberg_id"]), "title": r.get("gutenberg_Title") or r.get("title"),
                         "gutenberg_author": r.get("gutenberg_Author"), "genre": r["main_category"],
                         "downloads": int(r["gutenberg_Downloads"]), "downloads_sum": int(r["work_downloads_sum"]),
                         "work_id": int(r["work_id"]), "edition_ids": [int(x) for x in r["edition_ids"]],
                         "n_words": len((r.get("gutenberg_text_content") or "").split()),
                         "success_category": r["success_category"], "popularity_score": r["popularity_score"],
                         "goodreads_title": r.get("title"), "goodreads_rating": r.get("goodreads_rating"),
                         "goodreads_num_ratings": r.get("goodreads_num_ratings"),
                         "goodreads_num_reviews": r.get("num_reviews"),
                         "goodreads_first_published": r.get("first_published")})
    return pd.DataFrame(rows)


def quartile_label(pct: pd.Series) -> np.ndarray:
    return np.where(pct > .75, 1, np.where(pct <= .25, 0, -1))


def main():
    if not (SRC / "out/features_style.parquet").exists():
        sys.exit(f"put the group's Drive folder in {SRC} first")
    OUT.mkdir(parents=True, exist_ok=True)
    d = load_records(SRC / "deduplicated_final_data_categorized.jsonl.gz")
    cat = pd.read_csv(ROOT / "03_data/catalog/pg_catalog.csv", dtype=str)
    cat = cat.assign(book_id=cat["Text#"].astype(int)).drop_duplicates("book_id").set_index("book_id")
    cat_author = d.book_id.map(cat["Authors"])
    yb = cat_author.map(years)
    key = [author_key(a) for a in d.gutenberg_author.where(d.gutenberg_author.notna(), cat_author)]
    d["author"] = [f"unknown_{i}" if k in ANON else k for k, i in zip(key, d.book_id)]
    d["author_birth"] = [b for b, _ in yb]
    d["author_death"] = [x for _, x in yb]

    # features first: every file below is restricted to nothing, the design joins on book_id
    style = pd.read_parquet(SRC / "out/features_style.parquet")
    style["book_id"] = style.book_id.astype("int64")
    style = style.drop(columns=[c for c in style.columns if c.startswith("meta_")])   # P3: not for the SVM
    B = sparse.load_npz(SRC / "out/features_bigrams.npz").tocsr()
    assert B.shape[0] == len(style)
    np.savez_compressed(OUT / "features_bigrams.npz", data=B.data, indices=B.indices, indptr=B.indptr,
             shape=np.array(B.shape), book_id=style.book_id.to_numpy())
    style.to_parquet(OUT / "features_style.parquet", index=False)
    shutil.copyfile(SRC / "out/vocab.json", OUT / "vocab.json")

    sp = pd.read_parquet(SRC / "splits_fixed.parquet")
    sp = sp.rename(columns={"gutenberg_id": "book_id"})
    chk = d.merge(sp, on="book_id", suffixes=("", "_s"), validate="1:1")
    assert len(chk) == len(d) and (chk.genre == chk.main_category).all() and (chk.success_category == chk.success_category_s).all()
    sp["fold"] = sp["fold"].where(~sp.heldout, 0)                      # 0 = held-out
    sp[["book_id", "fold", "heldout"]].to_parquet(OUT / "splits.parquet", index=False)

    d.assign(is_anthology=d.title.fillna("").str.contains(ANTHOLOGY), text_path="")[
        ["book_id", "title", "author", "author_birth", "author_death", "genre", "downloads", "n_words",
         "is_anthology", "text_path"]].to_parquet(OUT / "books.parquet", index=False)

    # labels are ranked over the modelled books only (those with features), as the plan says
    m = d[d.book_id.isin(style.book_id)].copy()
    g = m.groupby("genre")
    m["downloads_pct"] = g.downloads.rank(pct=True)
    m["sum_pct"] = g.downloads_sum.rank(pct=True)
    m["score_pct"] = g.popularity_score.rank(pct=True)
    team = m[["book_id", "popularity_score"]].assign(label=(m.success_category == "successful").astype("int64"),
                                                     downloads_pct=m.score_pct)
    team.to_parquet(OUT / "labels_team.parquet", index=False)
    m[["book_id", "downloads", "downloads_pct"]].assign(label=quartile_label(m.downloads_pct).astype("int64")) \
        .to_parquet(OUT / "labels_naive.parquet", index=False)
    m[["work_id", "book_id", "downloads_sum"]].rename(columns={"book_id": "canonical_book_id"}) \
        .assign(downloads_pct=m.sum_pct, label=quartile_label(m.sum_pct).astype("int64")) \
        .to_parquet(OUT / "labels.parquet", index=False)
    eg = d[["work_id", "book_id", "edition_ids"]].rename(columns={"book_id": "canonical_book_id"}).explode("edition_ids")
    eg = eg.rename(columns={"edition_ids": "book_id"})[["book_id", "work_id", "canonical_book_id"]].astype("int64")
    eg.to_parquet(OUT / "edition_groups.parquet", index=False)

    # ---- audit of the group's label (no Goodreads column is ever a feature) ----
    fp = pd.to_numeric(m.goodreads_first_published.astype(str).str.extract(r"(\d{4})$")[0], errors="coerce")
    ok = fp.notna() & m.author_death.notna()
    late = fp > m.author_death + 20
    X = np.column_stack([np.log1p(m.downloads_sum), np.log1p(m.goodreads_num_ratings),
                         np.log1p(m.goodreads_num_reviews.fillna(0)), m.goodreads_rating.fillna(0)])
    def r2(cols):
        res = tot = 0.0
        for _, ix in m.groupby("genre").indices.items():
            A = np.column_stack([np.ones(len(ix)), X[ix][:, cols]]); y = m.popularity_score.to_numpy()[ix]
            res += ((y - A @ np.linalg.lstsq(A, y, rcond=None)[0]) ** 2).sum(); tot += ((y - y.mean()) ** 2).sum()
        return float(1 - res / tot)
    q = m.sum_pct
    ext = (q <= .25) | (q > .75)
    top = q > .75
    audit = {
        "score_r2_within_genre_all_four_inputs": r2([0, 1, 2, 3]),
        "score_r2_within_genre_downloads_only": r2([0]),
        "score_r2_within_genre_goodreads_only": r2([1, 2, 3]),
        "goodreads_checkable": int(ok.sum()),
        "goodreads_first_published_20y_after_author_death": float(late[ok].mean()),
        "agreement_with_downloads_label_on_extreme_quartiles": float((top[ext] == (m.success_category[ext] == "successful")).mean()),
        "top_quartile_downloads_labelled_unsuccessful": int((top & (m.success_category == "unsuccessful")).sum()),
        "top_quartile_downloads_n": int(top.sum()),
        "share_successful": float((m.success_category == "successful").mean()),
    }
    # author check on the group's split
    c = m.merge(sp[["book_id", "fold", "heldout"]], on="book_id")
    named = c[~c.author.str.startswith("unknown_")]
    audit["authors_in_train_and_heldout"] = int((named.groupby("author").heldout.nunique() > 1).sum())
    audit["authors_in_several_folds"] = int((named[~named.heldout].groupby("author").fold.nunique() > 1).sum())
    info = {"source": "group Drive folder (splits_fixed.parquet, out/), downloaded 2026-11-30",
            "n_works": len(d), "n_modelled": len(m), "n_without_features": len(d) - len(m),
            "n_multi_edition_works": int((d.edition_ids.map(len) > 1).sum()), "label_audit": audit}
    (OUT / "DATA_INFO.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
