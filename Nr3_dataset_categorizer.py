import ast
import gzip
import json
import re
import time
from collections import Counter
from functools import lru_cache

from category_mapper import map_to_main_category

INPUT_PATH = "final_dataset.jsonl.gz"
OUTPUT_PATH = "final_data_cleaned.jsonl.gz"
N_SAMPLES = 4  # number of books whose results are printed
PROGRESS_INTERVAL = 1_000  # print category counts while processing large datasets

CATEGORY_FIELDS = ("gutenberg_categories", "gutenberg_subjects", "goodreads_categories")

# Catch-all labels: only counted if a book has no more specific category,
# otherwise the generic "Fiction" tag would dominate almost every novel.
FALLBACK_CATEGORIES = {"General / Misc / Unclassified", "Fiction"}

def to_list(value):
    """Convert a category field (list, JSON string or Python list string) into a list."""
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        value = value.strip()
        for parser in (json.loads, ast.literal_eval):
            try:
                parsed = parser(value)
                if isinstance(parsed, list):
                    return parsed
            except (json.JSONDecodeError, ValueError, SyntaxError):
                pass
        return [value] if value else []
    return []


def collect_category_terms(book):
    """All category terms of a book, without duplicates (gutenberg_subjects
    usually repeats gutenberg_categories, which would double the counts)."""
    terms = []
    seen = set()
    for field in CATEGORY_FIELDS:
        for term in to_list(book.get(field)):
            if isinstance(term, str) and term.strip():
                key = term.strip().casefold()
                if key not in seen:
                    seen.add(key)
                    terms.append(term.strip())
    return terms


@lru_cache(maxsize=100_000)
def cached_map_to_main_category(term):
    return map_to_main_category(term)


def category_shares(book):
    """Count the main-category mentions of a book and return their shares,
    sorted from highest to lowest."""
    mapped = [
        cached_map_to_main_category(term)
        for term in collect_category_terms(book)
    ]
    specific = [category for category in mapped if category not in FALLBACK_CATEGORIES]
    counts = Counter(specific if specific else mapped)

    total = sum(counts.values())
    if total == 0:
        return {}

    # stable sort -> on a tie the category mentioned first stays in front
    return {
        category: round(count / total, 4)
        for category, count in sorted(counts.items(), key=lambda item: -item[1])
    }


def allocate_main_category(shares):
    """The main category is the one with the highest share."""
    if not shares:
        return "General / Misc / Unclassified"
    return max(shares, key=shares.get)


def print_book_result(index, book):
    print(f"[{index}] {book.get('title') or book.get('gutenberg_Title')}")
    print(f"    main_category  : {book['main_category']}")
    print("    category_shares:")
    for category, share in book["category_shares"].items():
        print(f"        {share:7.2%}  {category}")
    print("-" * 60)


def load_books(input_path):
    """Load the compressed JSONL dataset into memory for faster processing."""
    books = []
    started_at = time.monotonic()

    with gzip.open(input_path, "rt", encoding="utf-8") as input_file:
        for line in input_file:
            if not line.strip():
                continue
            books.append(json.loads(line))
            if len(books) % PROGRESS_INTERVAL == 0:
                elapsed = time.monotonic() - started_at
                rate = len(books) / elapsed if elapsed else 0
                print(
                    f"Loaded {len(books)} books into memory "
                    f"({rate:,.0f} books/s)",
                    flush=True,
                )

    return books


def main(input_path=INPUT_PATH, output_path=OUTPUT_PATH, n_samples=N_SAMPLES):
    """Load the dataset into memory, add categories, and write the cleaned data."""
    books = load_books(input_path)
    total_books = len(books)
    print(f"Loaded {total_books} books into memory; starting categorization.", flush=True)

    main_category_counts = Counter()
    mentioned_counts = Counter()
    started_at = time.monotonic()

    with gzip.open(output_path, "wt", encoding="utf-8") as output_file:
        for index, book in enumerate(books):
            shares = category_shares(book)
            book["main_category"] = allocate_main_category(shares)
            book["category_shares"] = shares

            output_file.write(json.dumps(book, ensure_ascii=False) + "\n")

            if index < n_samples:
                print_book_result(index, book)
            main_category_counts[book["main_category"]] += 1
            mentioned_counts.update(shares.keys())
            processed_books = index + 1
            if processed_books % PROGRESS_INTERVAL == 0:
                elapsed = time.monotonic() - started_at
                rate = processed_books / elapsed if elapsed else 0
                print(
                    f"\nProcessed {processed_books}/{total_books} books "
                    f"({rate:,.0f} books/s); current main-category counts:",
                    flush=True,
                )
                for category, count in sorted(
                    main_category_counts.items(),
                    key=lambda item: (-item[1], item[0]),
                ):
                    print(f"{count:7d}  {category}")

    print("\nBOOKS PER CATEGORY")
    print("  main      = books with this category as main_category")
    print("  mentioned = books with this category anywhere in category_shares")
    print(f"{'main':>7} {'%':>7} {'mentioned':>10} {'%':>7}  category")
    all_categories = set(main_category_counts) | set(mentioned_counts)
    for category in sorted(
        all_categories,
        key=lambda c: (-main_category_counts[c], -mentioned_counts[c], c),
    ):
        main_count = main_category_counts[category]
        mentioned = mentioned_counts[category]
        print(
            f"{main_count:7d} {main_count / max(total_books, 1):7.2%} "
            f"{mentioned:10d} {mentioned / max(total_books, 1):7.2%}  {category}"
        )
    print(f"{total_books:7d} {'100.00%':>7}  total books")

    print(f"\nWrote {total_books} book(s) to {output_path}")

if __name__ == "__main__":
    main()