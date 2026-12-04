# -*- coding: utf-8 -*-
import gzip
import json
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path
import nltk
import pandas as pd
import requests
from datasets import load_dataset
import bs4
from bs4 import BeautifulSoup

# downlaoding tokenizer models
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "Chrome/115.0.0.0 Safari/537.36"
    )
}

def clean_title(title: str) -> str:
    if not isinstance(title, str):
        return ""
    # Remove subtitles after colons/semicolons and non-alphanumeric noise
    title = re.sub(r"[\:\;\(\)].*", "", title)
    return re.sub(r"\W+", " ", title.lower()).strip()

def build_gutenberg_catalog_index():
    print("Downloading Project Gutenberg catalog CSV...")
    catalog_url = "https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv"
    pg_df = pd.read_csv(catalog_url)

    # only english books
    pg_df = pg_df[pg_df["Language"] == "en"].copy()
    pg_df["clean_title"] = pg_df["Title"].apply(clean_title)

    pg_lookup = {}
    for _, row in pg_df.iterrows():
        t = row["clean_title"]
        if t and t not in pg_lookup:
            # Parse subjects/genres into clean list
            raw_subjects = str(row.get("Subjects", "")).split(";")
            clean_subjects = [s.strip() for s in raw_subjects if s.strip()]

            pg_lookup[t] = {
                "book_id": int(row["Text#"]),
                "subjects": clean_subjects,
            }

    print(f"Loaded {len(pg_lookup)} English Gutenberg titles into memory.")
    return pg_lookup

def match_goodreads_to_gutenberg(pg_lookup: dict, target_books_per_category: int = 50, min_ratings: int = 10):

    goodreads_ds = load_dataset("BrightData/Goodreads-Books", split="train", streaming=True)

    filtered_goodreads_books = []
    processed_count = 0

    for row in goodreads_ds:
        processed_count += 1
        # if processed_count == 100000:
        #     print(f"the search has been stopped early")
        #     break

        # Progress indicator every 50,000 processed rows
        if processed_count % 50000 == 0:
            print(
                f"[Step 1] Streamed {processed_count:,} rows | "
                f"Kept {len(filtered_goodreads_books):,} valid books so far..."
            )

        title = row.get("name")
        num_ratings = row.get("num_ratings")
        num_reviews = row.get("num_reviews")

        # Enforce > min_ratings and non-empty title
        if num_ratings is None or num_ratings <= min_ratings or not title:
            continue

        # Extract targeted fields
        rating = row.get("star_rating")

        isbn = row.get("id")
        categories = row.get("genres")
        publishdate = row.get("first_published")

        # Append to filtered list

        filtered_goodreads_books.append(
            {
                "isbn": str(isbn).strip(),
                "title": title.strip(),
                "categories": categories,
                "rating": rating,
                "num_ratings": num_ratings,
                "num_reviews": num_reviews,
                "first_published": publishdate,
            }
        )

    print(f"\n--> Step 1 Complete: Total filtered Goodreads candidates = "
        f"{len(filtered_goodreads_books):,}\n"
    )

    # Compare Filtered Goodreads Candidates against Gutenberg Catalog
    matched_books = []
    seen_gutenberg_ids = set()
    category_counts = defaultdict(int)

    for idx, book in enumerate(filtered_goodreads_books, start=1):
        title = book["title"]
        c_title = clean_title(title)

        # print every 100 evaluated books
        if idx % 100 == 0:
            print(f"[Step 2] Checked {idx}/{len(filtered_goodreads_books)} books | " f"Total Matched: {len(matched_books)}"            )

        if c_title in pg_lookup:
            pg_info = pg_lookup[c_title]
            b_id = pg_info["book_id"]

            if b_id in seen_gutenberg_ids:
                continue

            gutenberg_subjects = pg_info["subjects"]

            # Cap tracking per Gutenberg category
            valid_categories = []
            for cat in gutenberg_subjects:
                if category_counts[cat] < target_books_per_category:
                    valid_categories.append(cat)

            if not valid_categories:
                continue

            # Reserve book & update counts
            seen_gutenberg_ids.add(b_id)
            for cat in valid_categories:
                category_counts[cat] += 1

            matched_books.append(
                {
                    "title": title,
                    "isbn": book["isbn"],
                    "gutenberg_id": b_id,
                    "goodreads_rating": book["rating"],
                    "goodreads_num_ratings": book["num_ratings"],
                    "goodreads_categories": book["categories"],
                    "first_published": book["first_published"],
                    "num_reviews": book["num_reviews"],
                    "gutenberg_subjects": gutenberg_subjects,
                    "gutenberg_categories": valid_categories,
                }
            )

            print(
                f"  [MATCHED #{len(matched_books)}] ID {b_id}: '{title}' | "
                f"Ratings: {book['num_ratings']} | Categories: {valid_categories}"
            )

    print(
        f"SUMMARY: Selected {len(matched_books)} unique Gutenberg books across categories."
    )
    print("=" * 60)
    # return matched_books, filtered_goodreads_books
    return matched_books

target_books_per_category = 5
min_ratings = 10
output_filepath = "final_gutenberg_dataset.json"

pg_lookup = build_gutenberg_catalog_index()

matched_manifest = match_goodreads_to_gutenberg(pg_lookup=pg_lookup, target_books_per_category=target_books_per_category, min_ratings=min_ratings)

manifest_path = Path("matched_manifest.json")

with manifest_path.open("w", encoding="utf-8") as f:
    json.dump(matched_manifest, f, ensure_ascii=False, indent=2, default=str)

print(f"Saved {len(matched_manifest)} matches to {manifest_path.resolve()}")
