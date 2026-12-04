import argparse
import gzip
import json
import re
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import requests

RDF_NS = {
    "dcterms": "http://purl.org/dc/terms/",
    "pgterms": "http://www.gutenberg.org/2009/pgterms/",
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
}
DEFAULT_USER_AGENT = (
    "bookscraper/1.0 (course final project; "
)
SUBJECT_SEPARATOR = " -- "

def parse_reading_level(text: str) -> tuple[float | None, str | None]:
    match = re.search(
        r"Reading ease score:\s*([\d.]+)\s*\(([^)]+)\)",
        text or "",
    )
    if not match:
        return None, None
    return float(match.group(1)), match.group(2).strip()


def replace_with_retry(temporary_path: Path, target_path: Path) -> None:
    for attempt in range(5):
        try:
            temporary_path.replace(target_path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(1)


class RequestLimiter:
    def __init__(self, delay_seconds: float) -> None:
        self.delay_seconds = delay_seconds
        self.next_request_at = 0.0

    def wait(self) -> None:
        wait_seconds = self.next_request_at - time.monotonic()
        if wait_seconds > 0:
            time.sleep(wait_seconds)
        self.next_request_at = time.monotonic() + self.delay_seconds


def text_file_path(book_id: int) -> str:
    """Return the path used by the main Gutenberg rsync collection."""
    padded = str(book_id).zfill(4)
    return f"{'/'.join(padded)}/{book_id}/{book_id}.txt"


def parse_rdf(book_id: int, rdf_text: str) -> tuple[dict[str, Any], str | None]:
    root = ET.fromstring(rdf_text)
    ebook = root.find("pgterms:ebook", RDF_NS)
    if ebook is None:
        raise ValueError(f"RDF for book {book_id} has no ebook element")

    def value(path: str) -> str | None:
        node = ebook.find(path, RDF_NS)
        return node.text.strip() if node is not None and node.text else None

    reading_level_text = value("pgterms:marc908")
    reading_score, reading_classification = parse_reading_level(
        reading_level_text or ""
    )
    text_urls = []
    for file_node in ebook.findall("dcterms:hasFormat/pgterms:file", RDF_NS):
        format_value = file_node.find(
            "dcterms:format/rdf:Description/rdf:value", RDF_NS
        )
        about = file_node.get(f"{{{RDF_NS['rdf']}}}about")
        if (
            format_value is not None
            and format_value.text
            and format_value.text.startswith("text/plain")
            and about
        ):
            text_urls.append(about)
    text_url = next(
        (
            url
            for url in text_urls
            if "/files/" in url and url.endswith("-0.txt")
        ),
        text_urls[0] if text_urls else None,
    )

    author_node = ebook.find("dcterms:creator/pgterms:agent", RDF_NS)
    author = (
        author_node.findtext("pgterms:name", default="", namespaces=RDF_NS).strip()
        if author_node is not None
        else None
    )
    downloads = value("pgterms:downloads")

    metadata = {
        "gutenberg_Title": value("dcterms:title"),
        "gutenberg_Author": author,
        "gutenberg_Release Date": value("dcterms:issued"),
        "gutenberg_Language": value("dcterms:language/rdf:Description/rdf:value"),
        "gutenberg_Downloads": int(downloads) if downloads else None,
        "gutenberg_Reading Level": reading_level_text,
        "reading_ease_score": reading_score,
        "reading_ease_classification": reading_classification,
        # "gutenberg_text_url": text_url,
    }
    return metadata, text_url


def fetch_rdf(
    book_id: int,
    cache_dir: Path,
    session: requests.Session,
    limiter: RequestLimiter,
) -> tuple[dict[str, Any], str | None]:
    cache_path = cache_dir / f"pg{book_id}.rdf"
    if cache_path.exists():
        return parse_rdf(book_id, cache_path.read_text(encoding="utf-8"))

    limiter.wait()
    url = f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.rdf"
    response = session.get(url, timeout=30)
    response.raise_for_status()
    cache_path.write_text(response.text, encoding="utf-8")
    return parse_rdf(book_id, response.text)


def download_text_http(
    book_id: int,
    text_url: str | None,
    text_path: Path,
    session: requests.Session,
    limiter: RequestLimiter,
) -> str | None:
    if text_path.exists():
        return text_path.read_text(encoding="utf-8", errors="replace")

    urls = [text_url] if text_url else []
    urls.extend(
        [
            f"https://www.gutenberg.org/files/{book_id}/{book_id}-0.txt",
            f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt",
        ]
    )
    for url in dict.fromkeys(urls):
        limiter.wait()
        response = session.get(url, timeout=60)
        if response.status_code == 200:
            text_path.write_text(
                response.content.decode("utf-8", errors="replace"),
                encoding="utf-8",
            )
            return text_path.read_text(encoding="utf-8", errors="replace")
    return None


def sync_rsync_texts(
    book_ids: list[int],
    source: str,
    text_dir: Path,
    rsync_binary: str,
) -> set[int]:
    """Fetch matching text files in one rsync invocation."""
    files_from = text_dir / "rsync-files-from.txt"
    files_from.write_text(
        "\n".join(text_file_path(book_id) for book_id in book_ids) + "\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            rsync_binary,
            "-av",
            "--files-from",
            str(files_from),
            source,
            str(text_dir),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    files_from.unlink(missing_ok=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"rsync failed with exit code {result.returncode}:\n{result.stderr}"
        )

    available = set()
    for book_id in book_ids:
        candidate = text_dir / text_file_path(book_id)
        if candidate.exists():
            available.add(book_id)
    return available


def load_processed_ids(path: Path) -> set[int]:
    if not path.exists():
        return set()

    processed_ids: set[int] = set()
    with gzip.open(path, "rt", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSONL in {path} at line {line_number}"
                ) from error
            if not isinstance(record, dict) or "gutenberg_id" not in record:
                raise ValueError(
                    f"Record at line {line_number} in {path} "
                    "has no gutenberg_id"
                )
            processed_ids.add(int(record["gutenberg_id"]))
    return processed_ids


def append_record(record: dict[str, Any], path: Path) -> None:
    with gzip.open(path, "at", encoding="utf-8") as file:
        json.dump(record, file, ensure_ascii=False)
        file.write("\n")


def save_progress(
    next_index: int,
    path: Path,
    skipped_books: list[dict[str, Any]],
) -> None:
    temporary_path = path.with_name(path.name + ".tmp")
    temporary_path.write_text(
        json.dumps(
            {
                "next_index": next_index,
                "skipped_books": skipped_books,
            }
        ),
        encoding="utf-8",
    )
    replace_with_retry(temporary_path, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("matched_manifest.json"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("final_dataset.jsonl.gz"),
    )
    parser.add_argument(
        "--progress",
        type=Path,
        default=Path("final_dataset.progress.json"),
    )
    parser.add_argument("--metadata-cache", type=Path, default=Path("gutenberg_rdf_cache"))
    parser.add_argument("--text-cache", type=Path, default=Path("gutenberg_text_cache"))
    parser.add_argument("--rsync-source", help="Optional rsync source/module")
    parser.add_argument("--rsync-binary", default="rsync")
    parser.add_argument("--delay", type=float, default=1)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    args = parser.parse_args()
    if args.checkpoint_every < 1:
        parser.error("--checkpoint-every must be at least 1")

    args.metadata_cache.mkdir(exist_ok=True)
    args.text_cache.mkdir(exist_ok=True)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    total_books = len(manifest)
    legacy_output = args.output.with_name("final_dataset.json.gz")
    if not args.output.exists() and legacy_output.exists():
        raise FileNotFoundError(
            f"{legacy_output} exists, but {args.output} does not. "
            "Run migrate_matched_dataset.py before starting the scraper."
        )
    processed_ids = load_processed_ids(args.output)
    if args.progress.exists():
        progress = json.loads(args.progress.read_text(encoding="utf-8"))
        next_index = int(progress.get("next_index", 0))
        skipped_books = progress.get("skipped_books", [])
        if not isinstance(skipped_books, list):
            skipped_books = []
    else:
        next_index = 0
        skipped_books = []
    next_index = max(0, min(next_index, total_books))
    remaining_ids = [
        int(item["gutenberg_id"])
        for item in manifest[next_index:]
        if int(item["gutenberg_id"]) not in processed_ids
    ]
    if args.rsync_source and remaining_ids:
        synced_ids = sync_rsync_texts(
            remaining_ids,
            args.rsync_source,
            args.text_cache,
            args.rsync_binary,
        )
        print(f"rsync provided {len(synced_ids)}/{len(remaining_ids)} text files")

    session = requests.Session()
    session.headers["User-Agent"] = DEFAULT_USER_AGENT
    limiter = RequestLimiter(args.delay)

    for index, manifest_item in enumerate(
        manifest[next_index:], start=next_index
    ):
        book_id = int(manifest_item["gutenberg_id"])
        print(f"[{index + 1}/{total_books}] Starting ID {book_id}")
        checkpoint_due = (
            (index + 1) % args.checkpoint_every == 0
            or index + 1 == total_books
        )

        if book_id in processed_ids:
            if checkpoint_due:
                save_progress(index + 1, args.progress, skipped_books)
            print(f"[{index + 1}/{total_books}] Already saved; skipping ID {book_id}")
            continue

        metadata, text_url = fetch_rdf(
            book_id, args.metadata_cache, session, limiter
        )
        text_path = args.text_cache / f"{book_id}.txt"
        mirror_path = args.text_cache / text_file_path(book_id)
        if not text_path.exists() and mirror_path.exists():
            text_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(mirror_path, text_path)

        raw_text = download_text_http(
            book_id, text_url, text_path, session, limiter
        ) if not text_path.exists() else text_path.read_text(
            encoding="utf-8", errors="replace"
        )
        if raw_text is None:
            if not any(
                item.get("gutenberg_id") == book_id
                for item in skipped_books
                if isinstance(item, dict)
            ):
                skipped_books.append(
                    {
                        "gutenberg_id": book_id,
                        "reason": "no plain-text download available",
                    }
                )
            save_progress(index + 1, args.progress, skipped_books)
            print(
                f"[{index + 1}/{total_books}] SKIPPED ID {book_id}: "
                "no plain-text download available"
            )
            continue
        record = dict(manifest_item)
        record.update(metadata)
        record["gutenberg_text_content"] = raw_text
        append_record(record, args.output)
        processed_ids.add(book_id)
        if checkpoint_due:
            save_progress(index + 1, args.progress, skipped_books)
        print(
            f"[{index + 1}/{total_books}] SUCCESS ID {book_id}: "
            f"{metadata.get('gutenberg_Title')}"
        )

    print(f"Wrote or retained {len(processed_ids)} records in {args.output}")


if __name__ == "__main__":
    main()
