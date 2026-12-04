"""The stand-in builder's pure helpers (the full build needs spaCy + the real files)."""
import numpy as np
import pandas as pd

from mock.build_mock import make_splits, parse_author, quartile_labels
from mock.genres import assign_genre
from mock.style import count_syllables, split_sentences, spread_sample, surface_features


def test_parse_author():
    assert parse_author("Dickens, Charles, 1812-1870; Other, A.") == ("Dickens, Charles", 1812, 1870)
    name, b, d = parse_author("Still, Henry, 1920-")
    assert name == "Still, Henry" and b == 1920 and np.isnan(d)
    name, b, d = parse_author("Homer, 751? BCE-651? BCE")
    assert name == "Homer" and b == -751
    assert parse_author(None)[0] is None


def test_assign_genre_priority():
    assert assign_genre("Category: Novels; Category: Science-Fiction & Fantasy") == "Science fiction & fantasy"
    assert assign_genre("Category: Novels; Category: British Literature") == "General fiction"
    assert assign_genre("Category: History - American; Category: Biographies") == "Biography"
    assert assign_genre("Best Books Ever Listings") is None


def test_quartile_labels():
    lab = quartile_labels(pd.Series([0.1, 0.25, 0.5, 0.76, 1.0]))
    assert lab.tolist()[:2] == [0, 0] and np.isnan(lab[2]) and lab.tolist()[3:] == [1, 1]


def test_make_splits_grouped():
    books = pd.DataFrame({"book_id": range(60), "author": [f"a{i % 20}" for i in range(60)]})
    s = make_splits(books, np.random.default_rng(0))
    m = s.assign(author=books["author"])
    assert (m.groupby("author")["fold"].nunique() == 1).all()
    assert (m.groupby("author")["heldout"].nunique() == 1).all()
    assert set(s["fold"]) <= {1, 2, 3, 4, 5}
    assert 0 < s["heldout"].mean() < 0.3


def test_sentences_and_sampling():
    text = "Mr. Smith went home. It was late! Was it?\n\nCHAPTER I\n\nShe said \"yes.\" Then left."
    s = split_sentences(text)
    assert s[0] == "Mr. Smith went home."
    assert "CHAPTER I" not in s
    assert len(spread_sample(list(range(5000)), 1000)) == 1000
    assert spread_sample([1, 2, 3], 1000) == [1, 2, 3]
    picked = spread_sample(list(range(10_000)), 1000)
    assert picked[0] == 0 and picked[-1] == 9999


def test_surface_features():
    f = surface_features(["The cat sat on the mat.", "\"Hello, there!\" she said."])
    assert f["sent_len_mean"] == 5.0 and 0 < f["dialogue_share"] <= 1 and f["exclaim_share"] == 0
    assert count_syllables("table") == 2 and count_syllables("cat") == 1
