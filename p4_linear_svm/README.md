# P4 · Linear SVM

## Main result: stylometric features only (agreed with the group on Dec 2)

| | |
|---|---|
| Inputs | the 104 stylometric features from P3 only (no metadata, no word pairs, no downloads) |
| Answer | `popular` T/F = the group's `success_category` (popularity score above the category average). **All books are used, none left aside.** |
| Learning | 7,450 books of 3,694 authors, the group's 5 author-grouped folds, C tuned inside each training part |
| Cross-validation | balanced accuracy **0.535 ± 0.023** (chance 0.5); labels shuffled 500 times: 0.500, p = 0.002 |
| Test on unseen authors (run once) | 1,881 books of 916 authors: balanced accuracy **0.548** (95% CI 0.523–0.571), accuracy 0.546, ROC AUC 0.571 |

- Notebook: `notebooks/P4_style_success.ipynb` (plain scikit-learn, outputs saved)
- Results: `results/style_success/` (`style_dataset.csv`, `summary.json`, `report_draft.md`, `tables/`, `figures/`)
- Commands: `.venv/bin/python scripts/style_only.py --label success` (the held-out test is locked after its one run),
  then `.venv/bin/python scripts/make_style_notebook.py --label success`

**Earlier tries, not the answer:** `results/style_only/` and `notebooks/P4_style_only.ipynb` use a downloads label
(top vs bottom 25% within the category), which leaves the middle half of the books out. Everything below documents
the first exploration with metadata and word pairs (modes `full`, `full_downloads`).



The question: how much does writing style add over metadata when predicting whether a Gutenberg book is in the
popular group **within its genre**? And which single features go with popularity (R1, R2)?
The package also covers the SVM side of R3 (P5's rules used as features) and R4 (with vs without dedup).

Everything reads the **contract files** from plan v4, p. 3. There are three modes:

| `--mode` | Data | Label |
|---|---|---|
| `full` | the group's data and split (`data/full` in this folder) | the group's `success_category` |
| `full_downloads` | same books, same split | plan v4: top vs bottom quartile of downloads within genre, after dedup |
| `sample` | November stand-in files (not in the repository; pipeline check only) | top vs bottom quartile |

## Setup (once)

```bash
cd p4_linear_svm
./setup.sh      # Python 3.12 venv with the pinned versions in requirements.txt, spaCy model, Jupyter kernel
./start.sh      # runs the experiments once if there are no results yet, then opens the dashboard
```

## Commands

| Command | What it does | Time |
|---|---|---|
| `.venv/bin/python -m p4svm demo-20ng` | Starter task 2: SVM on 20 Newsgroups (atheism vs christian), TF-IDF inside the pipeline | ~20 s |
| `.venv/bin/python -m p4svm validate --mode full` | Checks every contract file's columns, types and joins | 1 s |
| `.venv/bin/python -m p4svm run --mode sample --quick` | Pipeline check: E1–E8 with small grids and 30 permutations | ~1 min |
| `.venv/bin/python -m p4svm run --mode full_downloads --n-jobs 5` | All experiments, full grids, 500 permutations | ~55 min |
| `.venv/bin/python -m p4svm run --mode full --n-jobs 5` | Same for the group's label (twice the books) | ~95 min |
| `.venv/bin/python scripts/extra_checks.py full_downloads --wide` | Fold-by-fold differences and a wider tuning grid for a finished run | ~1 h |
| `.venv/bin/python -m p4svm dashboard` | Local dashboard → http://127.0.0.1:8807 | |
| `.venv/bin/python -m p4svm final --mode full` | **Held-out authors, once.** Writes a lock file and refuses a second run (`--force` overrides; don't) | |
| `.venv/bin/python -m p4svm build-mock` | Rebuilds `03_data/mock_sample` from the scrape and `pg_catalog.csv` (spaCy) | ~5 min |
| `.venv/bin/python -m pytest` | 39 tests: unit, contract, leakage guards, full end-to-end run, dashboard API | ~20 s |
| `./notebook.sh` | Opens `notebooks/P4_svm.ipynb` in JupyterLab (then Run → Run All Cells) | |
| `.venv/bin/python scripts/make_notebook.py --execute` | Regenerates and runs `notebooks/P4_svm.ipynb` top to bottom | ~1 min |
| `.venv/bin/python scripts/make_drive_bundle.py` | Google Drive / Colab version of the notebook plus its zip, in `06_drive/` | ~1 min |

Outputs go to `results/<mode>/`:
- `summary.json` (every number)
- `tables/*.csv|md`
- `figures/*.png` (for the report)
- `report_draft.md` (SVM section and P4 results, filled with the numbers, with character counts against the budget)
- `predictions_primary.csv`
- `run.log`

## Experiments

| | Question | Plan |
|---|---|---|
| E1 | Baselines: chance, majority, stratified random, metadata only | R1 |
| E2 | Ablation over 7 feature-family sets (meta, style, bigrams and combinations), plus a genre × family heat map | R1 |
| E10 | One SVM per genre vs one for all genres vs trained on the other genres only (`scripts/genre_models.py <mode>`) | R1 |
| E2b | Paired fold differences: what style and bigrams add on top of the other families | R1 |
| E3 | Permutation test: labels shuffled within genre, folds and params fixed | R1 |
| E4 | Threshold-gap curve: top/bottom 10 / 20 / 25 % | R1 |
| E5 | Weights: mean ± SD over folds, sign stability, top features per family | R2 |
| E6 | `labels_naive` vs `labels` (after P2's dedup), plus how much download mass moved | R4 |
| E7 | `all` vs `all + rules` (P5's rules as 0/1 features, bins fitted per training fold) | R3 |
| E8 | Random CV vs author-grouped CV (how much a non-grouped split would overstate the result) | check |
| E9 | Held-out authors, once (`final`) | final |

## How it avoids the usual mistakes

- **Style is judged by paired differences.** `E2_paired` compares feature sets on the same folds and books, with an interval that resamples authors.
- **Authors never cross folds.** Outer folds come from `splits.parquet`, and the inner tuning folds are GroupKFold by author. An assert checks that no author is in both train and test.
- **No leakage.** TF-IDF, imputation, scaling and rule bins sit inside the sklearn `Pipeline`, so they are refitted on each training fold.
- **Nested CV.** C (and the bigram block weight) are tuned on inner folds only.
- **Bigram block norm-matched.** A TF-IDF row has norm 1 while the ~100 standardised dense columns have norm ~10. Without the weight `sqrt(n_dense) × {0.3, 1, 3}`, the bigrams contribute nothing.
- **Primary model fixed in advance** (`all`). The best of 7 configurations is reported but not used as the headline.
- **Downloads are never a feature.** `meta` covers author dates, length, the author's corpus count, anthology flag and genre.
- **Mean ± SD over folds** for balanced accuracy, ROC-AUC, accuracy and macro-F1. Per-genre numbers carry an author-bootstrap CI.

## Code map

```
p4svm/config.py        paths, grids, seed; P4_SAMPLE_DIR / P4_FULL_DIR / P4_RESULTS_DIR env overrides
p4svm/contracts.py     schemas, loading and validation of the contract files
p4svm/design.py        labels and feature blocks -> one sparse design matrix (+ folds, held-out mask)
p4svm/transformers.py  Densify, BlockWeight, RuleFeatures (train-fold quantile bins)
p4svm/model.py         feature-family sets -> Pipeline + parameter grid
p4svm/cv.py            run_svm (nested grouped CV) -> SVMResult (metrics, OOF predictions, weights)
p4svm/experiments.py   Runner: E1-E8, tables, figures, report; run_final (E9)
p4svm/figures.py       report figures (matplotlib)
p4svm/report.py        report_draft.md with character counts
dashboard/             Flask app + vanilla JS + vendored Chart.js (no internet needed)
mock/                  stand-in builder (genres from bookshelves, spaCy style features, bigrams)
tests/                 synthetic contract data with a planted signal; e2e + dashboard tests
```

## When the group's data changes

1. Put the Drive files in `03_data/group_drive/`: `splits_fixed.parquet`, `deduplicated_final_data_categorized.jsonl.gz` and the `out/` folder (not `out/parts`).
2. `.venv/bin/python scripts/import_group_data.py` writes `03_data/full/` and prints a check of the label and the split.
3. `.venv/bin/python -m p4svm validate --mode full`
4. `.venv/bin/python -m p4svm run --mode full`, and the same with `--mode full_downloads`.
5. P5's `rules.json` goes in `03_data/full/`. Without it E7 is skipped with a note.
6. At the very end, once: `.venv/bin/python -m p4svm final --mode full`.

Authors are matched on a normalised name (accents, years and roles removed). The few authors that the split still puts
in two places are dropped from the training side, so test sets stay exactly as the group defined them.

## Caveats of the mock run (do not report these numbers)

- About 100 development books in 6 genres, so the SDs are large and per-genre cells hold 9–35 books.
- The mock edition groups contain no duplicates, so E6 shows identical rows. The real test needs P2's LSH groups.
- The mock rules were mined on all development books, so E7 is optimistic. P5 should mine inside each training fold, or the gain should be judged on held-out authors only.
- The style features are a stand-in for P3's (spaCy on 1,000 spread-out sentences). The real ones may differ in name and number. The code takes any numeric columns.
