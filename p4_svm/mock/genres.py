"""Map Gutenberg bookshelves ("Category: ...") to one genre per book.

Books sit on several shelves (e.g. "Novels" + "British Literature" + "Romance"), but the
label is defined *within* a genre, so every book needs exactly one. Rule used here:
the first entry of GENRE_PRIORITY that matches any of the book's shelves wins, so
specific genres beat generic ones ("Science-Fiction & Fantasy" beats "Novels").

This is a proposal for P1 (who owns the real genre mapping); agree on it as a group.
"""
from __future__ import annotations

# (genre name, list of shelf names that map to it), most specific first.
GENRE_PRIORITY: list[tuple[str, list[str]]] = [
    ("Science fiction & fantasy", ["Category: Science-Fiction & Fantasy"]),
    ("Crime & mystery", ["Category: Crime, Thrillers and Mystery"]),
    ("Children & young adult", ["Category: Children & Young Adult Reading"]),
    ("Romance", ["Category: Romance"]),
    ("Adventure", ["Category: Adventure"]),
    ("Historical fiction", ["Category: Historical Novels"]),
    ("Short stories", ["Category: Short Stories"]),
    ("Humour", ["Category: Humour"]),
    ("Poetry", ["Category: Poetry"]),
    ("Drama", ["Category: Plays/Films/Dramas"]),
    ("Biography", ["Category: Biographies"]),
    ("History", [
        "Category: History - Modern (1750+)", "Category: History - American",
        "Category: History - European", "Category: History - Other",
        "Category: History - Warfare", "Category: History - British",
        "Category: History - Ancient", "Category: History - Medieval/Middle Ages",
        "Category: History - Royalty", "Category: History - Religious",
        "Category: History - Early Modern (c. 1450-1750)", "Category: History - Schools & Universities",
    ]),
    ("Religion & philosophy", ["Category: Religion/Spirituality", "Category: Philosophy & Ethics"]),
    ("Essays & speeches", ["Category: Essays, Letters & Speeches"]),
    ("Travel", ["Category: Travel Writing"]),
    ("General fiction", ["Category: Novels", "Category: Classics of Literature"]),
]

# Genres that are not prose narrative; excluded from the modelling set (plan: "prose works").
NON_PROSE = {"Poetry", "Drama"}


def parse_shelves(bookshelves: str | None) -> list[str]:
    if not isinstance(bookshelves, str):
        return []
    return [s.strip() for s in bookshelves.split(";") if s.strip()]


def assign_genre(bookshelves: str | None) -> str | None:
    shelves = set(parse_shelves(bookshelves))
    for genre, names in GENRE_PRIORITY:
        if shelves.intersection(names):
            return genre
    return None
