# Investigating Stylometric Features in Books to Predict Popularity

Group project for 02807 Computational Tools for Data Science (DTU, autumn 2026). We match Project Gutenberg books
with Goodreads, remove duplicate editions with MinHash/LSH, measure the writing style of every book with 104
stylometric features, and ask whether style tells popular and unpopular books apart within a genre
(A-priori rules, SVM and random forest).

**Start here:** [`final_notebook/`](final_notebook/) holds one notebook with all parts in the order of the report,
the data it needs and its saved outputs. It runs in about 5 minutes, also in Google Colab:
[open in Colab](https://colab.research.google.com/github/turbotorni/bookscraper/blob/main/final_notebook/02807_gutenberg_popularity.ipynb).

## Repository layout

| Folder | Part of the report | Main files |
|---|---|---|
| [`p1_data_pipeline/`](p1_data_pipeline/) | Data collection: Goodreads–Gutenberg matching, scraping, categories, popularity index | `Nr1_match_datasets.py`, `Nr2_scrape_matched_books_final.py`, `Nr3_dataset_categorizer.py`, `category_mapper.py`, `Nr4_textcleaner_and_pop_metric.py`, `wordclouder.ipynb`; `first_scraper/` is the first version |
| [`p2_deduplication/`](p2_deduplication/) | Duplicate editions: MinHash and LSH | `p2_final_jsonl_auto.py` |
| [`p3_features/`](p3_features/) | Stylometric features (spaCy) | `extract_features.py`, `run_p3.sh` (HPC), `pipeline_walkthrough.ipynb`, `README.md` |
| [`p4_linear_svm/`](p4_linear_svm/) | Linear SVM with author-grouped cross-validation | see its `README.md` |
| [`p5_apriori/`](p5_apriori/) | A-priori association rules | `apriori_full.py`, `books_metadata.jsonl.gz` |
| [`p6_svm_rf/`](p6_svm_rf/) | SVM (RBF) and random forest, evaluation and figures | `svm_train.py`, `rf_train.py`, `cv_table.py`, `evaluate.py`, `feature_direction.py`, `feature_importance.py` |
| [`final_notebook/`](final_notebook/) | Everything above in one notebook, with a check of every reported number | `02807_gutenberg_popularity.ipynb` |
| `data/` | Shared datasets (Git LFS) | `final_data_categorized.jsonl.gz`, `deduplicated_final_data_categorized.jsonl.gz`, `books.parquet` |

## Pipeline

```
Goodreads + Gutenberg catalogues
  -> p1 Nr1 match -> Nr2 scrape (10,515 books) -> Nr3 categories
  -> p2 MinHash/LSH deduplication (10,510 works)
  -> p1 Nr4 popularity index (Score100) and text cleaning (10,291 books, 28 categories)
  -> p3 104 stylometric features
  -> p5 A-priori rules | p4 linear SVM | p6 SVM and random forest
```

## Data

The full raw scrape with all book texts (`final_dataset.jsonl.gz`, 1.4 GB) is on the project Google Drive and is not
in this repository; the final notebook downloads it only when its `RUN_FULL_DATA` switch is on. The files in `data/`
are stored with Git LFS (`git lfs install` before cloning to get their contents).

## Team

| Part | Member |
|---|---|
| P1 data collection, P6 SVM and random forest | Laurenz |
| P2 deduplication | Rasmus |
| P3 stylometric features | Alessandro |
| P4 linear SVM, final notebook | Bianca |
| P5 A-priori | Nicholas |
