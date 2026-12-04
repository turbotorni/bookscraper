import gzip
import json
import math
import os
import re
from collections import Counter
from statistics import mean, median

FILE_PATH = r"data\deduplicated_final_data_categorized.jsonl.gz"
CATEGORY_DATASET_PATH = r"data\deduplicated_final_data_by_category.json.gz"
MIN_CATEGORY_BOOKS = 50
SAVE_PROGRESS_INTERVAL = 1000

W_QUALITY = 40
W_DOWNLOADS = 30
W_RATINGS = 15
W_REVIEWS = 15

def number_or_zero(value):
    if value is None:
        return 0
    try:
        number = float(value)
        return number if math.isfinite(number) else 0
    except (TypeError, ValueError):
        return 0


def clean_book_text(text):
    if not isinstance(text, str):
        return text

    text = text.replace("\\r\\n", " ").replace("\\n", " ").replace("\\r", " ")
    start_match = re.search(
        r"\*\*\*\s*START OF (?:TH(?:IS|E) )?PROJECT GUTENBERG EBOOK.*?\*\*\*",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    if start_match:
        text = text[start_match.end():]

    end_match = re.search(
        r"\*\*\*\s*END OF (?:TH(?:IS|E) )?PROJECT GUTENBERG EBOOK.*?\*\*\*",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    if end_match:
        text = text[:end_match.start()]

    transcriber_note = re.compile(
        r"\A\s*\[(?:transcriber's note|transcription note)\b.*?\]\s*",
        re.IGNORECASE | re.DOTALL,
    )
    text = transcriber_note.sub("", text)

    lines = text.splitlines()
    header_line = re.compile(
        r"^\s*(?:(?i:BY)\s+[A-Z][A-Za-z.'’-]*(?:\s+[A-Z][A-Za-z.'’-]*)*|"
        r"(?i:ILLUSTRATED\s+BY|TRANSLATED\s+BY|EDITED\s+BY)\b.*)\s*$",
    )
    header_indices = [
        index for index, line in enumerate(lines[:30])
        if header_line.match(line)
    ]
    if header_indices:
        text = "\n".join(lines[header_indices[-1] + 1:])
        text = transcriber_note.sub("", text)

    text = re.sub(r"(?im)(?:^|\n)\s*THE END[.!]?\s*\Z", "", text)
    text = text.replace('"', "").replace("\\", "")
    return re.sub(r"\s+", " ", text).strip()

def load_books(file_path=FILE_PATH):
    print(f"Loading books from {file_path}...", flush=True)
    with gzip.open(file_path, "rt", encoding="utf-8") as file:
        books = [json.loads(line) for line in file if line.strip()]
    for book in books:
        if "gutenberg_text_content" in book:
            book["gutenberg_text_content"] = clean_book_text(
                book["gutenberg_text_content"]
            )
    print(f"Loaded {len(books)} books", flush=True)
    return books


def remove_small_categories(books, minimum=MIN_CATEGORY_BOOKS):
    category_counts = Counter(
        str(book.get("main_category") or "")
        for book in books
    )
    kept_categories = {
        category
        for category, count in category_counts.items()
        if category and count >= minimum
    }
    removed_categories = {
        category
        for category, count in category_counts.items()
        if category and count < minimum
    }
    filtered_books = [
        book
        for book in books
        if str(book.get("main_category") or "") in kept_categories
    ]
    return filtered_books, kept_categories, removed_categories


def add_popularity_metrics(books):
    genre_books = {}
    for book in books:
        genre = str(book.get("main_category") or "General / Misc / Unclassified")
        genre_books.setdefault(genre, []).append(book)

    genre_means = {}
    sorted_genres = sorted(genre_books)
    total_genres = len(sorted_genres)
    print(
        f"Calculating popularity metrics for {total_genres} categories...",
        flush=True,
    )

    for genre_index, genre in enumerate(sorted_genres, start=1):
        genre_items = genre_books[genre]
        print(
            f"[Category {genre_index}/{total_genres}] "
            f"{genre}: {len(genre_items)} books",
            flush=True,
        )
        valid_ratings = [
            number_or_zero(book.get("goodreads_rating"))
            for book in genre_items
            if number_or_zero(book.get("goodreads_rating")) > 0
        ]
        rating_count_values = [
            max(number_or_zero(book.get("goodreads_num_ratings")), 0)
            for book in genre_items
        ]
        download_values = [
            max(number_or_zero(book.get("gutenberg_Downloads")), 0)
            for book in genre_items
        ]
        review_values = [
            max(number_or_zero(book.get("num_reviews")), 0)
            for book in genre_items
        ]

        mean_rating = mean(valid_ratings) if valid_ratings else 0
        confidence_threshold = median(rating_count_values) if rating_count_values else 0
        log_download_max = math.log1p(max(download_values, default=0))
        log_ratings_max = math.log1p(max(rating_count_values, default=0))
        log_reviews_max = math.log1p(max(review_values, default=0))

        def normalized_log(value, maximum):
            if maximum <= 0:
                return 0
            return min(max(math.log1p(value) / maximum, 0), 1)

        genre_scores = []
        for book in genre_items:
            rating = number_or_zero(book.get("goodreads_rating"))
            if rating <= 0:
                rating = mean_rating

            rating_count = max(number_or_zero(book.get("goodreads_num_ratings")), 0)
            downloads = max(number_or_zero(book.get("gutenberg_Downloads")), 0)
            reviews = max(number_or_zero(book.get("num_reviews")), 0)

            denominator = rating_count + confidence_threshold
            bayesian_rating = (
                (rating_count * rating + confidence_threshold * mean_rating)
                / denominator
                if denominator > 0
                else mean_rating
            )

            score = (
                W_QUALITY * min(max(bayesian_rating / 5, 0), 1)
                + W_DOWNLOADS * normalized_log(downloads, log_download_max)
                + W_RATINGS * normalized_log(rating_count, log_ratings_max)
                + W_REVIEWS * normalized_log(reviews, log_reviews_max)
            )
            book["popularity_score"] = round(score, 6)
            genre_scores.append(score)

        genre_mean = mean(genre_scores) if genre_scores else 0
        genre_means[genre] = genre_mean
        for book in genre_items:
            rounded_genre_mean = round(genre_mean, 6)
            book["popularity_genre_mean"] = rounded_genre_mean
            book["success_category"] = (
                "successful"
                if book["popularity_score"] >= rounded_genre_mean
                else "unsuccessful"
            )
        print(
            f"[Category {genre_index}/{total_genres}] {genre} complete "
            f"(mean score: {genre_mean:.6f})",
            flush=True,
        )

    print("Popularity metric calculation complete", flush=True)
    return genre_means


def save_books(books, file_path=FILE_PATH):
    temp_path = file_path + ".tmp"
    os.makedirs(os.path.dirname(file_path) or ".", exist_ok=True)
    print(f"Saving filtered flattened dataset to {file_path}...", flush=True)
    with gzip.open(temp_path, "wt", encoding="utf-8") as file:
        for index, book in enumerate(books, start=1):
            file.write(json.dumps(book, ensure_ascii=False) + "\n")
            if index % SAVE_PROGRESS_INTERVAL == 0:
                print(
                    f"[Flattened save] {index}/{len(books)} books",
                    flush=True,
                )
    os.replace(temp_path, file_path)
    print(f"[Flattened save] complete: {len(books)} books", flush=True)


def save_books_by_category(books, file_path=CATEGORY_DATASET_PATH):
    grouped = {}
    for book in books:
        category = str(book.get("main_category") or "General / Misc / Unclassified")
        grouped.setdefault(category, []).append(book)
    print(
        f"Grouping {len(books)} books into {len(grouped)} categories...",
        flush=True,
    )
    for category_index, category in enumerate(sorted(grouped), start=1):
        print(
            f"[Group {category_index}/{len(grouped)}] "
            f"{category}: {len(grouped[category])} books",
            flush=True,
        )

    temp_path = file_path + ".tmp"
    os.makedirs(os.path.dirname(file_path) or ".", exist_ok=True)
    print(f"Saving category-indexed dataset to {file_path}...", flush=True)
    with gzip.open(temp_path, "wt", encoding="utf-8") as file:
        json.dump(grouped, file, ensure_ascii=False)
    os.replace(temp_path, file_path)
    print(
        f"[Category save] complete: {len(grouped)} categories, "
        f"{len(books)} books",
        flush=True,
    )
    return grouped


def main():
    data = load_books()
    original_count = len(data)
    data, kept_categories, removed_categories = remove_small_categories(data)
    removed_count = original_count - len(data)

    genre_means = add_popularity_metrics(data)
    save_books(data)
    grouped = save_books_by_category(data)

    print(
        f"Filtered {removed_count} books across {len(removed_categories)} "
        f"categories with fewer than {MIN_CATEGORY_BOOKS} books"
    )
    print(f"Removed categories: {sorted(removed_categories)}")
    print(f"Saved {len(data)} books across {len(kept_categories)} categories in {FILE_PATH}")
    print(
        f"Saved category-indexed dataset with "
        f"{sum(len(category_books) for category_books in grouped.values())} books "
        f"in {CATEGORY_DATASET_PATH}"
    )
    print("Popularity score means by genre:")
    for genre, genre_mean in sorted(genre_means.items()):
        print(f"  {genre}: {genre_mean:.6f}")
    print(json.dumps(data[2], indent=4))

if __name__ == "__main__":
    main()