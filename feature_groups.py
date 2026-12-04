from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from data import load_split

HERE = Path(__file__).parent

GROUPS = {"POS": "pos_", "Dependency": "dep_", "Readability": "read_", "Sentence": "sent_", "Lexical": "lex_"}
FEATURE_SETS = [
    ["POS"], ["Dependency"], ["Readability"], ["Sentence"], ["Lexical"],
    ["POS", "Dependency"], ["POS", "Readability"], ["POS", "Sentence"], ["POS", "Lexical"],
    list(GROUPS),
]
BLOCKS = [5, 9]

GENRES = {
    "Historical Fiction": "Hist. fic.",
    "Fiction": "Fiction",
    "History": "History",
    "Mystery / Detective / Crime": "Mystery",
    "Travel / Geography / Places": "Travel",
    "Science Fiction": "Sci-fi",
    "Biography / Memoir / Autobiography": "Biogr.",
}

MODELS = {
    "svm": (
        make_pipeline(StandardScaler(), SVC(class_weight="balanced")),
        [
            {"svc__kernel": ["linear"], "svc__C": [0.01, 0.1, 1]},
            {"svc__kernel": ["rbf"], "svc__C": [0.1, 1, 10], "svc__gamma": ["scale", 0.001, 0.01]},
        ],
    ),
    "rf": (
        RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=0),
        {"max_depth": [None, 10, 5], "min_samples_leaf": [1, 5, 20], "max_features": ["sqrt", 0.3]},
    ),
}

X, y, _ = load_split("train")
X_test, y_test, labels_test = load_split("test")
genre_idx = labels_test.groupby("main_category").indices


def columns(groups):
    return [c for c in X.columns if c.startswith(tuple(GROUPS[g] for g in groups))]


def latex(table, title):
    best = table.max()
    header = " & ".join(GENRES.values())
    lines = [
        r"\begin{tabular}{l|" + "c" * len(GENRES) + "|c}",
        r"\toprule",
        r"\multirow{2}{*}{\textsc{Features}} & \multicolumn{" + str(len(GENRES)) + r"}{c|}{\textsc{Genre}} & \multirow{2}{*}{All} \\",
        r"\cmidrule(lr){2-" + str(len(GENRES) + 1) + "}",
        f" & {header} & " + r"\\",
        r"\midrule",
    ]
    for i, (name, row) in enumerate(table.iterrows()):
        if i in BLOCKS:
            lines.append(r"\midrule")
        cells = [rf"\textbf{{{v:.1f}}}" if v == best[c] else f"{v:.1f}" for c, v in row.items()]
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (HERE / f"feature_groups_{title}.tex").write_text("\n".join(lines))


for title, (model, grid) in MODELS.items():
    rows = {}
    for groups in FEATURE_SETS:
        cols = columns(groups)
        search = GridSearchCV(model, grid, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                              scoring="balanced_accuracy", n_jobs=-1)
        search.fit(X[cols], y)
        pred = search.predict(X_test[cols])

        name = "All features" if len(groups) == len(GROUPS) else "+".join(groups)
        row = {short: 100 * balanced_accuracy_score(y_test.iloc[genre_idx[g]], pred[genre_idx[g]])
               for g, short in GENRES.items()}
        row["All"] = 100 * balanced_accuracy_score(y_test, pred)
        rows[name] = row
        print(f"{title} {name:20s} {search.best_params_}  all = {row['All']:.1f}")

    table = pd.DataFrame(rows).T.round(1)
    print(table.to_string())
    table.to_csv(HERE / f"feature_groups_{title}.csv")
    latex(table, title)
