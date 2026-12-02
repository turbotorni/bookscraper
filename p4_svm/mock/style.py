"""Mock of P3's feature extraction: spread sentence sampling + spaCy style features + bigrams.

P3 owns the real version. This one follows the plan (Design #6: 1,000 sentences evenly
spaced across the body) so the feature table has realistic content and column names.
"""
from __future__ import annotations

import re
from collections import Counter

import numpy as np

UPOS = ["ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", "NUM", "PART",
        "PRON", "PROPN", "PUNCT", "SCONJ", "SYM", "VERB", "X"]

_ABBREV = ["Mr", "Mrs", "Ms", "Dr", "St", "Prof", "Capt", "Col", "Gen", "Lt", "Sr", "Jr",
           "Rev", "Hon", "No", "vs", "etc", "i.e", "e.g", "Mt", "Messrs"]
_ABBREV_RE = re.compile(r"\b(" + "|".join(re.escape(a) for a in _ABBREV) + r")\.")
_SPLIT_RE = re.compile(r"([.!?]+[\"”’')\]]*)\s+(?=[\"“‘'(\[]?[A-Z])")
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z']*")


def split_sentences(text: str) -> list[str]:
    """Fast rule-based splitter for whole books (spaCy on 5M-char texts is too slow)."""
    paragraphs = re.split(r"\n\s*\n", text.replace("\r", ""))
    out: list[str] = []
    for p in paragraphs:
        p = re.sub(r"\s+", " ", p).strip()
        if not p:
            continue
        p = _ABBREV_RE.sub(lambda m: m.group(1) + "<prd>", p)
        parts = _SPLIT_RE.split(p)
        # re.split with one capture group returns [chunk, delim, chunk, delim, ...]
        for i in range(0, len(parts), 2):
            s = parts[i] + (parts[i + 1] if i + 1 < len(parts) else "")
            s = s.replace("<prd>", ".").strip()
            n_words = len(s.split())
            if 3 <= n_words <= 120 and re.search(r"[a-z]", s):
                out.append(s)
    return out


def spread_sample(sentences: list[str], k: int = 1000) -> list[str]:
    """k sentences evenly spaced over the book (all of them if the book is shorter)."""
    n = len(sentences)
    if n <= k:
        return list(sentences)
    idx = np.unique(np.linspace(0, n - 1, k).round().astype(int))
    return [sentences[i] for i in idx]


def count_syllables(word: str) -> int:
    w = word.lower()
    groups = re.findall(r"[aeiouy]+", w)
    n = len(groups)
    if w.endswith("e") and not w.endswith(("le", "ee")) and n > 1:
        n -= 1
    return max(n, 1)


def surface_features(sentences: list[str]) -> dict[str, float]:
    """Features that need no parser: sentence/word length, readability, punctuation, vocabulary."""
    if not sentences:
        return {}
    words_per_sent = np.array([len(_WORD_RE.findall(s)) for s in sentences], dtype=float)
    words = [w for s in sentences for w in _WORD_RE.findall(s)]
    n_words = max(len(words), 1)
    n_sent = len(sentences)
    syll = sum(count_syllables(w) for w in words)
    joined = " ".join(sentences)
    lower = [w.lower() for w in words]
    ttr_window = lower[:5000]
    feats = {
        "sent_len_mean": float(words_per_sent.mean()),
        "sent_len_sd": float(words_per_sent.std()),
        "word_len_mean": float(np.mean([len(w) for w in words])) if words else np.nan,
        "long_word_share": float(np.mean([len(w) >= 7 for w in words])) if words else np.nan,
        "ttr_5000": len(set(ttr_window)) / max(len(ttr_window), 1),
        "flesch_reading_ease": 206.835 - 1.015 * (n_words / n_sent) - 84.6 * (syll / n_words),
        "fk_grade": 0.39 * (n_words / n_sent) + 11.8 * (syll / n_words) - 15.59,
        "dialogue_share": float(np.mean([bool(re.search(r"[\"“”]", s)) for s in sentences])),
        "question_share": float(np.mean([s.rstrip("\"”’') ").endswith("?") for s in sentences])),
        "exclaim_share": float(np.mean([s.rstrip("\"”’') ").endswith("!") for s in sentences])),
    }
    for name, ch in [("comma", ","), ("semicolon", ";"), ("colon", ":"), ("dash", "—")]:
        feats[f"{name}_per_100w"] = 100.0 * joined.count(ch) / n_words
    return feats


def parse_features(docs, dep_labels: list[str]) -> dict[str, float]:
    """POS and dependency-label proportions plus parse depth from spaCy Docs of one book."""
    pos = Counter()
    dep = Counter()
    n_tok = 0
    depths_max, depths_mean = [], []
    for doc in docs:
        toks = [t for t in doc if not t.is_space]
        if not toks:
            continue
        n_tok += len(toks)
        pos.update(t.pos_ for t in toks)
        dep.update(t.dep_ for t in toks)
        d = []
        for t in toks:
            depth, cur = 0, t
            while cur.head is not cur and depth < 100:
                cur = cur.head
                depth += 1
            d.append(depth)
        depths_max.append(max(d))
        depths_mean.append(float(np.mean(d)))
    n_tok = max(n_tok, 1)
    feats = {f"pos_{p}": pos[p] / n_tok for p in UPOS}
    feats.update({f"dep_{lab}": dep[lab] / n_tok for lab in dep_labels})
    feats["parse_depth_max_mean"] = float(np.mean(depths_max)) if depths_max else np.nan
    feats["parse_depth_token_mean"] = float(np.mean(depths_mean)) if depths_mean else np.nan
    return feats
