"""Generate and run notebooks/P4_style_only.ipynb (the style-only model agreed on Dec 2).

    python scripts/make_style_notebook.py

The notebook needs only results/style_only/ (style_dataset.csv, summary.json, figures). It redoes the
cross-validation with plain scikit-learn from style_dataset.csv, so every step is visible, and shows the
held-out result saved by scripts/style_only.py (that test is run once and not repeated here).
"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

CELLS = [
    md("""# P4 · Linear SVM on stylometric features only

**Question:** can the writing style of a book alone tell us whether it is popular within its category?

* **Inputs:** only the 104 stylometric features from P3 (word types, sentence structure, vocabulary, readability).
  No metadata, no word pairs, and **no downloads**.
* **Answer the model learns:** `popular` = **T** or **F**. T = among the 25% most downloaded books of its category,
  F = among the 25% least downloaded. The middle half is left out. Downloads are used only to make this column.
* **Test:** the model learns on the training authors (5 folds, grouped by author), and is then tested once on
  authors it has never seen.
* **Score:** balanced accuracy, where 0.5 = coin flip and 1.0 = always right.

Every output is saved, so just reading needs nothing. To run it again in Google Colab: open the *Files* panel on
the left, upload `style_only.zip`, then *Runtime → Run all* (under a minute)."""),
    code("""import json
from pathlib import Path
import numpy as np
import pandas as pd
from IPython.display import Image, display
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

import zipfile
if not Path("style_only").exists():                     # Colab: upload style_only.zip in the Files panel
    for z in (Path("style_only.zip"), Path("/content/style_only.zip")):
        if z.exists():
            zipfile.ZipFile(z).extractall(".")
            break
candidates = [Path("../results/style_only"), Path("results/style_only"), Path("style_only"), Path(".")]
OUT = next(p for p in candidates if (p / "style_dataset.csv").exists())
pd.set_option("display.precision", 3)
data = pd.read_csv(OUT / "style_dataset.csv")
S = json.loads((OUT / "summary.json").read_text())
STYLE = [c for c in data.columns if c not in ("book_id", "title", "author", "category", "popular", "set", "fold")]
print(len(data), "books,", len(STYLE), "style features")"""),
    md("## 1. The data the model sees\nOne row per book: the style features and the T/F answer. There is no downloads column."),
    code("""data[["title", "author", "category", "popular", "set"] + STYLE[:5]].head()"""),
    code("""print(data.groupby("set")["popular"].value_counts().unstack())
groups = {"pos_": "word types (share of nouns, verbs, adjectives...)", "dep_": "sentence structure (grammar relations)",
          "sent_": "sentence types and length", "lex_": "vocabulary (word length, variety)", "read_": "readability"}
pd.DataFrame([{"prefix": k, "meaning": v, "features": sum(c.startswith(k) for c in STYLE)} for k, v in groups.items()])"""),
    md("""## 2. The model
A linear SVM gives every style feature a weight and adds them up: above zero → T, below → F. It looks for the
weights that separate T from F books with the widest margin. `C` sets how strictly it fits the training books;
it is chosen inside the training part only. Missing values are filled and every feature is put on the same scale,
also using the training part only."""),
    code("""def make_model():
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler()),
                     ("svm", LinearSVC(class_weight="balanced", max_iter=50_000, random_state=2807))])

C_GRID = {"svm__C": [0.0001, 0.001, 0.01, 0.1, 1.0]}
train = data[data["set"] == "train"].reset_index(drop=True)
X, y, authors, folds = train[STYLE].to_numpy(), (train["popular"] == "T").astype(int).to_numpy(), \\
    train["author"].to_numpy(), train["fold"].to_numpy()"""),
    md("""## 3. Learning on the training authors: 5 folds
Each fold is used once as the test part while the model learns on the other four. An author's books are never on
both sides. Inside the four training folds, `C` is chosen by a second, smaller split (also by author)."""),
    code("""rows, weights = [], []
for k in sorted(np.unique(folds)):
    te = folds == k
    tr = ~te & ~np.isin(authors, authors[te])      # same author never in train and test
    search = GridSearchCV(make_model(), C_GRID, cv=GroupKFold(n_splits=3), scoring="balanced_accuracy")
    search.fit(X[tr], y[tr], groups=authors[tr])
    pred, score = search.predict(X[te]), search.decision_function(X[te])
    rows.append({"fold": k, "train books": tr.sum(), "test books": te.sum(), "C": search.best_params_["svm__C"],
                 "balanced accuracy": balanced_accuracy_score(y[te], pred), "ROC AUC": roc_auc_score(y[te], score)})
    weights.append(search.best_estimator_[-1].coef_.ravel())
cv = pd.DataFrame(rows)
display(cv)
print(f"mean balanced accuracy {cv['balanced accuracy'].mean():.3f} ± {cv['balanced accuracy'].std():.3f} "
      f"(saved run: {S['cv']['balanced_accuracy']['mean']:.3f} ± {S['cv']['balanced_accuracy']['sd']:.3f})")"""),
    md("""## 4. Is it more than luck?
The T/F answers were shuffled 500 times within each category and the same test was repeated. The real score is far
outside what shuffled answers give."""),
    code("""p = S["permutation"]
print(f"real {p['observed']:.3f} vs shuffled {p['null_mean']:.3f} ± {p['null_sd']:.3f}, p = {p['p_value']:.3f} ({p['n']} shuffles)")
print("(this check keeps one C for all folds, so its real score differs slightly from the tuned 5-fold mean)")
display(Image(OUT / "figures" / "S2_permutation.png", width=600))"""),
    md("## 5. The test on unseen authors (run once)\nThe model learned on all training authors, then scored the books of authors it had never seen."),
    code("""h = S["heldout"]
print(f"{S['n_heldout']} books, {S['n_heldout_authors']} authors")
print(f"balanced accuracy {h['balanced_accuracy']:.3f} (95% range {h['balanced_accuracy_ci95'][0]:.3f}-{h['balanced_accuracy_ci95'][1]:.3f}), "
      f"accuracy {h['accuracy']:.3f}, ROC AUC {h['roc_auc']:.3f}")
c = h["confusion"]
display(pd.DataFrame({"predicted T": [c["T_predicted_T"], c["F_predicted_T"]], "predicted F": [c["T_predicted_F"], c["F_predicted_F"]]},
                     index=["really T", "really F"]))
display(Image(OUT / "figures" / "S1_scores.png", width=640))"""),
    md("""## 6. Which style features go with popularity
Mean weight over the 5 folds. Only features whose sign is the same in all 5 folds are worth reading. Weights show
what goes together with popularity, not what causes it, and related features share weight."""),
    code("""w = pd.DataFrame({"feature": STYLE, "mean weight": np.mean(weights, axis=0),
                  "same sign in folds": (np.sign(weights) == np.sign(np.mean(weights, axis=0))).sum(axis=0)})
w = w[w["same sign in folds"] == 5]
display(pd.concat([w.nlargest(10, "mean weight").assign(direction="towards T"),
                   w.nsmallest(10, "mean weight").assign(direction="towards F")]).reset_index(drop=True))
display(Image(OUT / "figures" / "S3_weights.png", width=600))"""),
    md("## 7. Per category (training folds)\nSmall categories have few books, so their scores jump around."),
    code("""pd.read_csv(OUT / "tables" / "S2_cv_per_category.csv").sort_values("books", ascending=False)"""),
    md("## 8. Report text (numbers filled in)"),
    code("""from IPython.display import Markdown
display(Markdown((OUT / "report_draft.md").read_text()))"""),
]


LABEL_DOWNLOADS = """* **Answer the model learns:** `popular` = **T** or **F**. T = among the 25% most downloaded books of its category,
  F = among the 25% least downloaded. The middle half is left out. Downloads are used only to make this column."""
LABEL_SUCCESS = """* **Answer the model learns:** `popular` = **T** or **F**, from the group's existing popularity measure
  (`success_category` in P3's files): T = successful, i.e. popularity score above the average of the book's category,
  F = unsuccessful. All books are used."""


def cells_for(name: str):
    import copy
    cells = copy.deepcopy(CELLS)
    if name == "style_only":
        return cells
    for c in cells:
        c["source"] = c["source"].replace("style_only", name).replace(LABEL_DOWNLOADS, LABEL_SUCCESS)
    assert LABEL_SUCCESS in cells[0]["source"]
    return cells


def main():
    import argparse
    from nbclient import NotebookClient
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", choices=["downloads", "success"], default="downloads")
    name = {"downloads": "style_only", "success": "style_success"}[ap.parse_args().label]
    nb = nbf.v4.new_notebook()
    nb.cells = cells_for(name)
    for i, c in enumerate(nb.cells):
        c["id"] = f"style-{i:02d}"
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    path = ROOT / "notebooks" / f"P4_{name}.ipynb"
    NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(path.parent)}}).execute()
    nbf.write(nb, path)
    print("wrote", path)


if __name__ == "__main__":
    main()
