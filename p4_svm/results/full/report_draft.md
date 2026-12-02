# P4 report draft (numbers filled in from the latest run)

| Section | Characters (no spaces) | Budget |
|---|---|---|
| SVM (outside technique) | 1397 | 2000 |
| Results (P4 part) | 1438 | ~1400 |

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
never choose hyper-parameters. The label is the group's success category (popularity score above the genre mean, 41% successful); class weights are balanced. We report balanced accuracy and ROC-AUC as mean ± SD over five folds. The primary model
(all families) was fixed before looking at results; the held-out authors are scored once.

## Results: SVM (R1, R2; parts of R3, R4)

**R1, how much style adds.** On 7450 development books (3694 authors), the metadata-only model reaches 0.569 ± 0.021 balanced accuracy, style alone 0.535 ± 0.023 and all families 0.593 ± 0.014 (chance 0.5; majority class 0.500 ± 0.000). A permutation test with labels shuffled within genre gives a null of 0.511 ± 0.006 and p = 0.002 for the primary model (500 shuffles). The best single configuration was 'meta+bigrams' (0.593 ± 0.019); we report it but the headline stays the pre-declared primary model.

Adding a family, same folds. style, given meta: +0.015 (better in 4/5 folds, 95% CI +0.003 to +0.027); style, given meta+bigrams: +0.000 (better in 2/5 folds, 95% CI -0.009 to +0.009).

**R2, which single features.** Features with a stable sign in at least 80% of folds: towards popular: sent_frac_simple, pos_CC, sent_p90_len, pos_POS; towards unpopular: dep_cc, dep_case, sent_std_len, dep_prep. Weights are standardised and correlated features share weight, so we read the sign and its stability, not the size.

**Label caveat.** Within genre the popularity score is almost fully explained by log downloads, log Goodreads ratings, log Goodreads reviews and the Goodreads rating (R² = 0.99); downloads alone explain 0.31. For 47% of the 8461 books that can be checked, the matched Goodreads entry was first published more than 20 years after the author died, so it is a later edition or another book. 678 of the 2359 books in the top download quartile of their genre are labelled unsuccessful.

**Author identity.** Random CV (authors allowed in both train and test) scores +0.015 balanced accuracy relative to author-grouped CV, which is how much a non-grouped evaluation would overstate the score.

