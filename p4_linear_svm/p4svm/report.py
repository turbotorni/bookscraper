"""Report draft for P4's sections, with every number filled in from summary.json.

Budget (plan v4): "Stylometric features & linear SVM (outside technique)" 2,000 characters
excluding spaces; P4's share of "Results (R1-R4)" (2,100 shared with P5/P2/P1).
`count_chars` uses the course rule: characters excluding whitespace.
"""
from __future__ import annotations

import re
from pathlib import Path

BUDGET = {"svm": 2000, "results": 1400}


def count_chars(text: str) -> int:
    """Characters excluding all whitespace (the DTU report limit rule). Markdown markup stripped."""
    t = re.sub(r"[#*_`|>]", "", text)
    return len(re.sub(r"\s+", "", t))


def _m(row, metric="balanced_accuracy"):
    if not row or row.get(f"{metric}_mean") is None:
        return "n/a"
    sd = row.get(f"{metric}_sd")
    return f"{row[f'{metric}_mean']:.3f} ± {sd:.3f}" if sd is not None else f"{row[f'{metric}_mean']:.3f}"


def _row(rows, model):
    return next((r for r in rows or [] if r.get("model") == model), None)


def label_text(ov: dict) -> str:
    src = ov.get("label_source", "naive")
    if src == "team":
        return (f"The label is the group's success category (popularity score above the genre mean, "
                f"{100 * (ov.get('label_balance_dev') or 0):.0f}% successful); class weights are balanced. We")
    return "Classes are balanced by construction (top vs bottom quartile of downloads within genre); we"


def svm_section(s: dict) -> str:
    ov = s.get("overview", {})
    feats = ov.get("features", {})
    return f"""## Stylometric features and linear SVM (technique not taught in the course)

**What it is.** A linear support vector machine (SVM) learns a weight per feature and predicts
"popular" when the weighted sum is positive. Training maximises the margin between the two classes
under a hinge loss; the parameter C trades margin width against training errors, so a small C means
a stronger L2 penalty and smaller weights. Because the model is linear, each weight is directly
readable as "this feature pushes towards popular or unpopular", which is why we use it rather
than a black-box classifier.

**Features.** Each book is one row with three families: metadata ({feats.get('meta', '?')} columns:
author era, length, corpus presence of the author, genre), style ({feats.get('style', '?')}: POS and
dependency-label proportions, sentence and word length, readability, punctuation, lexical
diversity, share of quoted sentences; from 1,000 evenly spaced sentences) and bigram counts ({feats.get('bigrams', '?')}).

**Design choices.** TF-IDF, median imputation, standardisation and the rule bins are fitted inside
the pipeline on training folds only. Folds are grouped by author, and training books whose author
(after normalising the name) is also in the test fold are dropped. C (and the relative weight of the
bigram block) are tuned by an inner author-grouped CV, i.e. nested cross-validation, so test folds
never choose hyper-parameters. {label_text(ov)} report balanced accuracy and ROC-AUC as mean ± SD over five folds. The primary model
(all families) was fixed before looking at results; the held-out authors are scored once.
"""


def _paired_lines(s: dict) -> list[str]:
    rows = [r for r in s.get("paired") or [] if r["added"].startswith("style")]
    if not rows:
        return []
    txt = "; ".join(f"{r['added']}: {round(r['diff_mean'], 3) + 0.0:+.3f} (better in {r['folds_improved']}/{r['n_folds']} folds, "
                    f"95% CI {r['ci_low']:+.3f} to {r['ci_high']:+.3f})" for r in rows)
    return [f"Adding a family, same folds. {txt}.", ""]


def results_section(s: dict) -> str:
    abl = s.get("ablation", [])
    base = s.get("baselines", [])
    perm = s.get("permutation", {})
    rvg = s.get("random_vs_grouped", {})
    dd = s.get("dedup", {})
    rules = s.get("rules", {})
    w = s.get("weights", {})
    allr, meta, style = _row(abl, "all"), _row(abl, "meta"), _row(abl, "style")
    best = max(abl, key=lambda r: r.get("balanced_accuracy_mean") or 0) if abl else None
    top_dense = [r for r in (w.get("dense", {}) or {}).get("top", [])]
    pos = [r["feature"].split(":", 1)[-1] for r in top_dense if r["mean_weight"] > 0 and r["sign_stability"] >= 0.8][:4]
    neg = [r["feature"].split(":", 1)[-1] for r in top_dense if r["mean_weight"] < 0 and r["sign_stability"] >= 0.8][:4]
    lines = [
        "## Results: SVM (R1, R2; parts of R3, R4)",
        "",
        f"**R1, how much style adds.** On {s.get('overview', {}).get('n_dev', '?')} development books "
        f"({s.get('overview', {}).get('n_authors_dev', '?')} authors), the metadata-only model reaches "
        f"{_m(meta)} balanced accuracy, style alone {_m(style)} and all families {_m(allr)} "
        f"(chance 0.5; majority class {_m(_row(base, 'majority class'))}). "
        f"A permutation test with labels shuffled within genre gives a null of "
        f"{perm.get('null_mean', float('nan')):.3f} ± {perm.get('null_sd', float('nan')):.3f} and p = "
        f"{perm.get('p_value', float('nan')):.3g} for the primary model "
        f"({perm.get('n_permutations', '?')} shuffles). The best single configuration was "
        f"'{best['model'] if best else '?'}' ({_m(best)}); we report it but the headline stays the "
        f"pre-declared primary model.",
        "",
        *_paired_lines(s),
        "**R2, which single features.** Features with a stable sign in at least 80% of folds: towards "
        f"popular: {', '.join(pos) or 'none'}; towards unpopular: {', '.join(neg) or 'none'}. "
        "Weights are standardised and correlated features share weight, so we read the sign and "
        "its stability, not the size.",
        "",
    ]
    a = (s.get("overview", {}).get("mock_info") or {}).get("label_audit")
    if a and s.get("overview", {}).get("label_source") == "team":
        lines += [f"**Label caveat.** Within genre the popularity score is almost fully explained by log downloads, "
                  f"log Goodreads ratings, log Goodreads reviews and the Goodreads rating (R² = "
                  f"{a['score_r2_within_genre_all_four_inputs']:.2f}); downloads alone explain "
                  f"{a['score_r2_within_genre_downloads_only']:.2f}. For "
                  f"{100 * a['goodreads_first_published_20y_after_author_death']:.0f}% of the "
                  f"{a['goodreads_checkable']} books that can be checked, the matched Goodreads entry was first "
                  f"published more than 20 years after the author died, so it is a later edition or another book. "
                  f"{a['top_quartile_downloads_labelled_unsuccessful']} of the {a['top_quartile_downloads_n']} "
                  f"books in the top download quartile of their genre are labelled unsuccessful.", ""]
    if rvg.get("table"):
        g = rvg["gap_balanced_accuracy"]
        sd = _row(rvg["table"], "author-grouped CV") or rvg["table"][0]
        small = abs(g) <= (sd.get("balanced_accuracy_sd") or 0)
        lines += [f"**Author identity.** Random CV (authors allowed in both train and test) scores "
                  f"{g:+.3f} balanced accuracy relative to author-grouped CV"
                  + (", less than the spread between folds, so author overlap explains little of the score."
                     if small else ", which is how much a non-grouped evaluation would overstate the score."), ""]
    if dd.get("table"):
        t = dd["table"]
        st = dd.get("stats", {})
        lines += [f"**R4, deduplication.** Without dedup {_m(t[0])}, with dedup {_m(t[1])}; "
                  f"{st.get('labels_changed_any', '?')} of {st.get('labels_compared', '?')} labels changed and "
                  f"{100 * st.get('download_mass_moved_share', 0):.1f}% of download mass moved between editions.", ""]
    if rules.get("table"):
        t = rules["table"]
        lines += [f"**R3, rules as features.** Adding {rules.get('n_rules')} validated rules changes balanced "
                  f"accuracy from {_m(t[0])} to {_m(t[1])} (paired fold difference "
                  f"{rules['paired_fold_diff_mean']:+.3f} ± {rules['paired_fold_diff_sd']:.3f}, better in "
                  f"{rules['folds_improved']}/{rules['n_folds']} folds). " + rules.get("leakage_note", ""), ""]
    return "\n".join(lines)


def write_draft(summary: dict, out_dir: Path) -> Path:
    svm, res = svm_section(summary), results_section(summary)
    warn = ""
    if summary.get("overview", {}).get("is_mock"):
        warn = ("> **MOCK DATA**: these numbers come from stand-in files built from a 476-book sample. "
                "Do not put them in the report; use `--mode full` or `--mode full_downloads`.\n\n")
    head = (f"# P4 report draft (numbers filled in from the latest run)\n\n{warn}"
            f"| Section | Characters (no spaces) | Budget |\n|---|---|---|\n"
            f"| SVM (outside technique) | {count_chars(svm)} | {BUDGET['svm']} |\n"
            f"| Results (P4 part) | {count_chars(res)} | ~{BUDGET['results']} |\n\n")
    path = Path(out_dir) / "report_draft.md"
    path.write_text(head + svm + "\n" + res + "\n", encoding="utf-8")
    return path
