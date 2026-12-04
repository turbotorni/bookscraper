# P4 report draft (numbers filled in from the latest run)

| Section | Characters (no spaces) | Budget |
|---|---|---|
| SVM (outside technique) | 1365 | 2000 |
| Results (P4 part) | 1228 | ~1400 |

## Stylometric features and linear SVM (technique not taught in the course)

**What it is.** A linear support vector machine (SVM) learns a weight per feature and predicts
"popular" when the weighted sum is positive. Training maximises the margin between the two classes
under a hinge loss; the parameter C trades margin width against training errors, so a small C means
a stronger L2 penalty and smaller weights. Because the model is linear, each weight is directly
readable as "this feature pushes towards popular or unpopular", which is why we use it rather
than a black-box classifier.

**Features.** Each book is one row with three families: metadata (34 columns:
author era, length, corpus presence of the author, genre), style (104: POS and
dependency-label proportions, sentence and word length, readability, punctuation, lexical
diversity, share of quoted sentences; from 1,000 evenly spaced sentences) and bigram counts (100000).

**Design choices.** TF-IDF, median imputation, standardisation and the rule bins are fitted inside
the pipeline on training folds only. Folds are grouped by author, and training books whose author
(after normalising the name) is also in the test fold are dropped. C (and the relative weight of the
bigram block) are tuned by an inner author-grouped CV, i.e. nested cross-validation, so test folds
never choose hyper-parameters. Classes are balanced by construction (top vs bottom quartile of downloads within genre); we report balanced accuracy and ROC-AUC as mean ± SD over five folds. The primary model
(all families) was fixed before looking at results; the held-out authors are scored once.

## Results: SVM (R1, R2; parts of R3, R4)

**R1, how much style adds.** On 3735 development books (2231 authors), the metadata-only model reaches 0.681 ± 0.018 balanced accuracy, style alone 0.593 ± 0.044 and all families 0.725 ± 0.016 (chance 0.5; majority class 0.500 ± 0.000). A permutation test with labels shuffled within genre gives a null of 0.491 ± 0.010 and p = 0.002 for the primary model (500 shuffles). The best single configuration was 'meta+bigrams' (0.729 ± 0.021); we report it but the headline stays the pre-declared primary model.

Adding a family, same folds. style, given meta: +0.022 (better in 5/5 folds, 95% CI +0.007 to +0.037); style, given meta+bigrams: -0.004 (better in 1/5 folds, 95% CI -0.013 to +0.006).

**R2, which single features.** Features with a stable sign in at least 80% of folds: towards popular: log_n_words, author_books_in_corpus, read_syll_per_word, sent_frac_subordinate; towards unpopular: author_death, lex_mean_word_len, sent_frac_quoted, read_flesch_ease. Weights are standardised and correlated features share weight, so we read the sign and its stability, not the size.

**Author identity.** Random CV (authors allowed in both train and test) scores +0.005 balanced accuracy relative to author-grouped CV, less than the spread between folds, so author overlap explains little of the score.

**R4, deduplication.** Without dedup 0.725 ± 0.013, with dedup 0.725 ± 0.016; 2 of 9385 labels changed and 0.0% of download mass moved between editions.

