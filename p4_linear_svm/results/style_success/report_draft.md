# P4 report draft: style-only SVM

## Method
A linear SVM (hinge loss, L2 penalty, balanced class weights) learns from the 104 stylometric features of P3 only. No metadata, word pairs or downloads are inputs. Popularity is a T/F label: the group's success_category, the existing popularity measure: T = popularity score above the average of the book's category, F = below; all books are used, and the label is computed per category and the categories are then pooled. Features are imputed and standardised inside each training fold. We use the group's five author-grouped folds (no author in both training and test) and tune C in an inner author-grouped search. A separate set of authors is held out and scored once.

## Results
On 7450 training books (3694 authors) the model reaches 0.535 ± 0.023 balanced accuracy over the five folds (ROC AUC 0.555 ± 0.022; 0.5 = chance). Shuffling T/F within category 500 times gives 0.500 ± 0.007, p = 0.002.
On the 1881 books of 916 held-out authors, scored once, balanced accuracy is 0.548 (95% CI 0.523–0.571, bootstrap over authors), accuracy 0.546, ROC AUC 0.571.

Largest weights with the same sign in all five folds, towards T: sent_p90_len, pos_VBD, sent_frac_coord_clause, dep_ccomp; towards F: dep_case, dep_cc, dep_auxpass, pos_JJ. Weights show association, not cause, and correlated features share weight.
