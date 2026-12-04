"""Build mock contract files from the 476-book scrape + the official Gutenberg catalog CSV.

Usage:
    python -m mock.build_mock --dataset <dataset.json.gz> --catalog <pg_catalog.csv> --out <dir>

Writes (names and columns exactly as in plan v4, p. 3):
    books.parquet            P1  book_id, title, author, author_birth, author_death, genre,
                                 downloads, n_words, is_anthology, text_path
    texts/<book_id>.txt      P1  cleaned text
    splits.parquet           P1  book_id, fold (1-5), heldout
    labels_naive.parquet     P1  book_id, label  (+ optional downloads_pct)
    edition_groups.parquet   P2  book_id, work_id, canonical_book_id
    labels.parquet           P1  work_id, canonical_book_id, downloads_sum, label (+ downloads_pct)
    features_style.parquet   P3  book_id + style columns
    features_bigrams.npz     P3  raw bigram counts (CSR parts + book_id)
    vocab.json               P3  bigram strings, column order of the npz
    rules.json               P5  rules mined on training folds
    MOCK_INFO.json           what is mocked and how

Goodreads fields from the scrape are ignored on purpose: the title-only match is wrong for
most books (see 04_notes/INSIGHTS.md).
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from .genres import NON_PROSE, assign_genre
from .style import parse_features, split_sentences, spread_sample, surface_features

SEED = 2807
MIN_WORDS = 5_000          # length filter for the modelling set
MIN_GENRE_BOOKS = 25       # sample-size floor per genre (plan fallback: keep the largest genres)
HELDOUT_AUTHOR_SHARE = 0.15
N_FOLDS = 5
QUANTILE = 0.25
ANTHOLOGY_RE = re.compile(
    r"\b(complete works|collected works|works of|anthology|omnibus|collection of|"
    r"selected (stories|works|poems)|the writings of|library of)\b", re.I)


# --------------------------------------------------------------------------- P1 stand-ins
def parse_author(field: str | None) -> tuple[str | None, float, float]:
    """'Dickens, Charles, 1812-1870; Other, A.' -> ('Dickens, Charles', 1812, 1870)."""
    if not isinstance(field, str) or not field.strip():
        return None, np.nan, np.nan
    first = field.split(";")[0].strip()
    m = re.search(r"(\d{3,4})\??\s*(BCE?)?\s*-\s*(\d{3,4})?", first)
    birth = death = np.nan
    if m:
        birth = float(m.group(1)) * (-1 if m.group(2) else 1)
        death = float(m.group(3)) if m.group(3) else np.nan
        name = first[: m.start()].strip().rstrip(",").strip()
    else:
        name = re.sub(r",?\s*(\d{3,4}\??\s*-|-\s*\d{3,4}).*$", "", first).strip().rstrip(",")
    return name or None, birth, death


def clean_text(text: str) -> str:
    """The scrape already removed header/footer; strip leftover licence markers just in case."""
    text = re.sub(r"^.*\*\*\*\s*START OF TH(IS|E) PROJECT GUTENBERG EBOOK.*?\*\*\*", "", text,
                  flags=re.S | re.I)
    text = re.sub(r"\*\*\*\s*END OF TH(IS|E) PROJECT GUTENBERG EBOOK.*$", "", text, flags=re.S | re.I)
    return text.strip()


def within_genre_pct(values: pd.Series, genres: pd.Series) -> pd.Series:
    """Percentile rank (0..1] of each value inside its genre."""
    return values.groupby(genres).rank(pct=True, method="average")


def quartile_labels(pct: pd.Series, q: float = QUANTILE) -> pd.Series:
    """1 = top q within genre, 0 = bottom q, NaN = middle (dropped)."""
    lab = pd.Series(np.nan, index=pct.index)
    lab[pct > 1 - q] = 1
    lab[pct <= q] = 0
    return lab


def make_splits(books: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Author-grouped folds: every author's books share one fold; 15% of authors held out."""
    authors = books["author"].drop_duplicates().to_numpy()
    rng.shuffle(authors)
    n_held = int(round(HELDOUT_AUTHOR_SHARE * len(authors)))
    held = set(authors[:n_held])
    sizes = books.groupby("author").size()
    rest = sorted(authors[n_held:], key=lambda a: (-sizes[a], rng.random()))
    load = np.zeros(N_FOLDS)
    fold_of = {}
    for a in rest:                       # greedy: biggest authors first into the lightest fold
        k = int(np.argmin(load + rng.random(N_FOLDS) * 1e-6))
        fold_of[a] = k + 1
        load[k] += sizes[a]
    for i, a in enumerate(sorted(held)):
        fold_of[a] = (i % N_FOLDS) + 1   # held-out rows still get a fold id (contract says 1-5)
    return pd.DataFrame({
        "book_id": books["book_id"].to_numpy(),
        "fold": books["author"].map(fold_of).astype("int64").to_numpy(),
        "heldout": books["author"].isin(held).to_numpy(),
    })


def normalise_title(t: str) -> str:
    t = re.sub(r"[^a-z0-9 ]", " ", str(t).lower())
    t = re.sub(r"\b(the|a|an|volume|vol|part|complete|illustrated|edition)\b", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def mock_edition_groups(books: pd.DataFrame) -> pd.DataFrame:
    """P2 stand-in: group books with the same author and normalised title (naive, not LSH)."""
    key = books["author"].astype(str) + "||" + books["title"].map(normalise_title)
    work_id = key.astype("category").cat.codes.astype("int64") + 1
    df = pd.DataFrame({"book_id": books["book_id"], "work_id": work_id, "downloads": books["downloads"]})
    canon = df.sort_values("downloads", ascending=False).groupby("work_id")["book_id"].first()
    df["canonical_book_id"] = df["work_id"].map(canon).astype("int64")
    return df[["book_id", "work_id", "canonical_book_id"]]


# --------------------------------------------------------------------------- P5 stand-in
def mock_rules(style: pd.DataFrame, labels: pd.DataFrame, splits: pd.DataFrame, k: int = 6) -> dict:
    """Not A-priori (that's P5's job): pick the single/pair quartile items with the highest lift
    for each class on the non-held-out books, in the rules.json format P4 consumes."""
    df = labels.merge(splits, on="book_id").merge(style, on="book_id")
    df = df[~df["heldout"]]
    feats = ["sent_len_mean", "pos_ADP", "pos_VERB", "pos_ADV", "pos_NOUN", "dialogue_share",
             "flesch_reading_ease", "parse_depth_max_mean", "ttr_5000", "comma_per_100w"]
    feats = [f for f in feats if f in df.columns]
    items = {}
    for f in feats:
        edges = np.nanquantile(df[f], [0.25, 0.5, 0.75])
        b = np.digitize(df[f], edges) + 1
        for q in (1, 4):
            items[(f, q)] = b == q
    y = df["label"].to_numpy() == 1
    cands = []
    keys = list(items)
    for i, a in enumerate(keys):
        for b in [None] + keys[i + 1:]:
            if b is not None and b[0] == a[0]:
                continue
            mask = items[a] & (items[b] if b is not None else True)
            sup = mask.mean()
            if mask.sum() < 8:
                continue
            for cls, yy in (("popular", y), ("unpopular", ~y)):
                conf = yy[mask].mean()
                lift = conf / max(yy.mean(), 1e-9)
                ante = [{"feature": a[0], "bin": int(a[1])}] + ([{"feature": b[0], "bin": int(b[1])}] if b else [])
                cands.append({"antecedent": ante, "consequent": cls, "support": float(sup),
                              "confidence": float(conf), "lift": float(lift)})
    cands.sort(key=lambda r: -r["lift"])
    chosen, seen = [], set()
    for r in cands:
        key = tuple((it["feature"], it["bin"]) for it in r["antecedent"])
        if key in seen:
            continue
        seen.add(key)
        chosen.append(r)
        if len(chosen) == k:
            break
    for i, r in enumerate(chosen, 1):
        r["id"] = f"r{i}"
    return {
        "version": 1,
        "mock": True,
        "binning": {"method": "quantile", "edges": [0.25, 0.5, 0.75],
                    "bins": "1 = lowest quartile ... 4 = highest; edges are re-fitted on each training fold by P4"},
        "rules": chosen,
    }


# --------------------------------------------------------------------------- main
def build(dataset: Path, catalog: Path, out: Path, n_process: int = 4, max_books: int | None = None,
          min_genre_books: int = MIN_GENRE_BOOKS) -> dict:
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    out.mkdir(parents=True, exist_ok=True)
    (out / "texts").mkdir(exist_ok=True)

    raw = json.load(gzip.open(dataset, "rt", encoding="utf-8"))
    if max_books:
        raw = raw[:max_books]
    cat = pd.read_csv(catalog, dtype=str)
    cat["book_id"] = cat["Text#"].astype(int)
    cat = cat.set_index("book_id")

    rows = []
    for r in raw:
        bid = int(r["gutenberg_id"])
        m = re.match(r"([\d,]+)", r.get("gutenberg_Downloads") or "")
        downloads = int(m.group(1).replace(",", "")) if m else None
        c = cat.loc[bid] if bid in cat.index else None
        if c is None or c["Type"] != "Text" or c["Language"] != "en" or downloads is None:
            continue
        name, birth, death = parse_author(c["Authors"])
        text = clean_text(r.get("gutenberg_text_content") or "")
        (out / "texts" / f"{bid}.txt").write_text(text, encoding="utf-8")
        rows.append({
            "book_id": bid,
            "title": str(c["Title"]).split("\n")[0].strip(),
            "author": name if name and name.lower() not in {"anonymous", "unknown", "various"} else f"unknown_{bid}",
            "author_birth": birth,
            "author_death": death,
            "genre": assign_genre(c["Bookshelves"]),
            "downloads": downloads,
            "n_words": len(text.split()),
            "is_anthology": bool(ANTHOLOGY_RE.search(str(c["Title"]))),
            "text_path": f"texts/{bid}.txt",
        })
    books = pd.DataFrame(rows)
    # length outliers count as anthologies too (plan P1 row)
    q1, q3 = books["n_words"].quantile([0.25, 0.75])
    books["is_anthology"] |= books["n_words"] > q3 + 3 * (q3 - q1)
    books["author_birth"] = books["author_birth"].astype("Int64")
    books["author_death"] = books["author_death"].astype("Int64")
    books["downloads"] = books["downloads"].astype("int64")
    books.to_parquet(out / "books.parquet", index=False)

    splits = make_splits(books, rng)
    splits.to_parquet(out / "splits.parquet", index=False)

    # modelling set: prose, has genre, passes length filter, not an anthology, genre big enough
    elig = books[books["genre"].notna() & ~books["genre"].isin(NON_PROSE)
                 & (books["n_words"] >= MIN_WORDS) & ~books["is_anthology"]].copy()
    big = elig["genre"].value_counts()
    elig = elig[elig["genre"].isin(big[big >= min_genre_books].index)]
    if len(elig) < 10:
        raise SystemExit(f"only {len(elig)} eligible books; lower --min-genre-books")
    elig["downloads_pct"] = within_genre_pct(elig["downloads"], elig["genre"])
    elig["label"] = quartile_labels(elig["downloads_pct"])
    ln = elig.dropna(subset=["label"])[["book_id", "label", "downloads_pct"]].copy()
    ln["label"] = ln["label"].astype("int64")
    # downloads_pct is an optional extra column: lets P4 redraw labels at 10/20% (threshold curve)
    # Keep the middle half too (label = -1) so other thresholds can be drawn from the same universe.
    mid = elig[elig["label"].isna()][["book_id", "downloads_pct"]].assign(label=-1)
    labels_naive = pd.concat([ln, mid], ignore_index=True)[["book_id", "label", "downloads_pct"]]
    labels_naive["label"] = labels_naive["label"].astype("int64")
    labels_naive.to_parquet(out / "labels_naive.parquet", index=False)

    groups = mock_edition_groups(books)
    groups.to_parquet(out / "edition_groups.parquet", index=False)
    g = groups.merge(books[["book_id", "downloads", "genre"]], on="book_id")
    works = g.groupby(["work_id", "canonical_book_id"], as_index=False)["downloads"].sum()
    works = works.rename(columns={"downloads": "downloads_sum"})
    works = works[works["canonical_book_id"].isin(elig["book_id"])]
    works["genre"] = works["canonical_book_id"].map(books.set_index("book_id")["genre"])
    works["downloads_pct"] = within_genre_pct(works["downloads_sum"], works["genre"])
    lab = quartile_labels(works["downloads_pct"])
    works["label"] = lab.fillna(-1).astype("int64")
    works[["work_id", "canonical_book_id", "downloads_sum", "label", "downloads_pct"]].to_parquet(
        out / "labels.parquet", index=False)

    # ------------------------------------------------------------------ P3 stand-in (spaCy)
    import spacy
    nlp = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
    dep_labels = sorted(nlp.get_pipe("parser").labels)
    feat_ids = elig["book_id"].tolist()
    samples, n_total = {}, {}
    for bid in feat_ids:
        sents = split_sentences((out / "texts" / f"{bid}.txt").read_text(encoding="utf-8"))
        n_total[bid] = len(sents)
        samples[bid] = spread_sample(sents, 1000)
    pairs = [(s, bid) for bid in feat_ids for s in samples[bid]]
    print(f"[mock] parsing {len(pairs):,} sampled sentences from {len(feat_ids)} books "
          f"with spaCy (n_process={n_process}) ...", flush=True)
    docs_by_book: dict[int, list] = {bid: [] for bid in feat_ids}
    t_parse = time.time()
    for i, (doc, bid) in enumerate(nlp.pipe(pairs, as_tuples=True, n_process=n_process, batch_size=256)):
        docs_by_book[bid].append(doc)
        if i and i % 50_000 == 0:
            print(f"[mock]   {i:,} sentences ({time.time() - t_parse:.0f}s)", flush=True)
    style_rows = []
    for bid in feat_ids:
        f = {"book_id": bid, "n_sentences_total": n_total[bid], "n_sentences_sampled": len(samples[bid])}
        f.update(surface_features(samples[bid]))
        f.update(parse_features(docs_by_book[bid], dep_labels))
        style_rows.append(f)
        docs_by_book[bid] = None
    style = pd.DataFrame(style_rows)
    style.to_parquet(out / "features_style.parquet", index=False)

    from sklearn.feature_extraction.text import CountVectorizer
    cv = CountVectorizer(lowercase=True, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z']+\b",
                         ngram_range=(2, 2), min_df=max(2 if len(feat_ids) < 50 else 5, int(0.02 * len(feat_ids))), dtype=np.int32)
    M = cv.fit_transform([" ".join(samples[b]) for b in feat_ids]).tocsr()
    np.savez_compressed(out / "features_bigrams.npz", data=M.data, indices=M.indices, indptr=M.indptr,
                        shape=np.array(M.shape), book_id=np.array(feat_ids, dtype=np.int64))
    (out / "vocab.json").write_text(json.dumps(cv.get_feature_names_out().tolist()), encoding="utf-8")

    rules = mock_rules(style, ln, splits)
    (out / "rules.json").write_text(json.dumps(rules, indent=2), encoding="utf-8")

    info = {
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seconds": round(time.time() - t0, 1),
        "source_dataset": str(dataset), "source_catalog": str(catalog),
        "n_books": int(len(books)), "n_eligible": int(len(elig)), "n_labeled": int(len(ln)),
        "genres": elig["genre"].value_counts().to_dict(),
        "n_bigrams": int(M.shape[1]), "n_style_features": int(style.shape[1] - 1),
        "params": {"MIN_WORDS": MIN_WORDS, "MIN_GENRE_BOOKS": min_genre_books, "QUANTILE": QUANTILE,
                   "HELDOUT_AUTHOR_SHARE": HELDOUT_AUTHOR_SHARE, "SEED": SEED},
        "mocked": {
            "books/splits/labels": "P1 stand-in: genre from pg_catalog.csv Category shelves, downloads from the scrape",
            "edition_groups": "P2 stand-in: same author + normalised title (not LSH)",
            "features_style/bigrams": "P3 stand-in: 1,000 spread sentences, spaCy en_core_web_sm",
            "rules": "P5 stand-in: highest-lift single/pair quartile items, not A-priori",
        },
    }
    (out / "MOCK_INFO.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"[mock] done in {info['seconds']}s -> {out}", flush=True)
    return info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--catalog", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-process", type=int, default=4)
    ap.add_argument("--max-books", type=int, default=None)
    ap.add_argument("--min-genre-books", type=int, default=MIN_GENRE_BOOKS)
    a = ap.parse_args(argv)
    build(a.dataset, a.catalog, a.out, a.n_process, a.max_books, a.min_genre_books)


if __name__ == "__main__":
    main()
