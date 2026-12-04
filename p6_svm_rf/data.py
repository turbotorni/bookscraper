from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent
SUCCESS_SHARE = 0.25
UNSUCCESSFUL_SHARE = 0.25


def load_split(split):
    books = pd.read_parquet(DATA_DIR / "features_style.parquet")
    test_ids = pd.read_parquet(DATA_DIR / "features_style_test.parquet", columns=["book_id"])["book_id"]

    pct = books.groupby("main_category")["popularity_score"].rank(pct=True)
    successful = pct > 1 - SUCCESS_SHARE
    unsuccessful = pct <= UNSUCCESSFUL_SHARE
    books["successful"] = successful.astype(int)
    books = books[successful | unsuccessful]

    is_test = books["book_id"].isin(test_ids)
    books = books[is_test if split == "test" else ~is_test].reset_index(drop=True)

    X = books.drop(columns=["book_id", "main_category", "popularity_score", "successful"])
    return X, books["successful"], books[["book_id", "main_category", "popularity_score"]]
