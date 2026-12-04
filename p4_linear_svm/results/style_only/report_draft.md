# P4 report draft: style-only SVM

## Method
A linear SVM (hinge loss, L2 penalty, balanced class weights) learns from the 104 stylometric features of P3 only. No metadata, word pairs or downloads are inputs. Popularity is a T/F label: T = top 25% of downloads within the book's category, F = bottom 25%; the middle half is left out, so the label is computed per category and the categories are then pooled. Features are imputed and standardised inside each training fold. We use the group's five author-grouped folds (no author in both training and test) and tune C in an inner author-grouped search. A separate set of authors is held out and scored once.

## Results
On 3735 training books (2231 authors) the model reaches 0.593 ± 0.044 balanced accuracy over the five folds (ROC AUC 0.628 ± 0.043; 0.5 = chance). Shuffling T/F within category 500 times gives 0.498 ± 0.010, p = 0.002.
On the 954 books of 565 held-out authors, scored once, balanced accuracy is 0.621 (95% CI 0.586–0.661, bootstrap over authors), accuracy 0.622, ROC AUC 0.650.

Largest weights with the same sign in all five folds, towards T: lex_ttr_10k, sent_frac_coord_clause, sent_frac_subordinate, dep_auxpass; towards F: lex_mean_word_len, pos_RP, dep_amod, sent_frac_quoted. Weights show association, not cause, and correlated features share weight.
