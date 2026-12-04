from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, recall_score

from data import load_split

HERE = Path(__file__).parent
MODELS = {"SVM": "svm_model.joblib", "Random forest": "rf_model.joblib"}
COLORS = {"SVM": "#257de0", "Random forest": "#f47230"}

X, y, labels = load_split("test")
y = y.to_numpy()
preds = {name: joblib.load(HERE / file).predict(X) for name, file in MODELS.items()}

rng = np.random.default_rng(0)
boot = [rng.integers(0, len(y), len(y)) for _ in range(2000)]

overall = []
for name, pred in preds.items():
    scores = [balanced_accuracy_score(y[i], pred[i]) for i in boot]
    lo, hi = np.percentile(scores, [2.5, 97.5])
    overall.append({
        "model": name,
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "ci_low": lo,
        "ci_high": hi,
        "recall_popular": recall_score(y, pred, pos_label=1),
        "recall_unpopular": recall_score(y, pred, pos_label=0),
    })
overall = pd.DataFrame(overall)
print(f"Test books: {len(y)}, popular: {y.mean():.1%}")
print(overall.round(3).to_string(index=False))
overall.to_csv(HERE / "eval_overall.csv", index=False)

rows = []
for category, idx in labels.groupby("main_category").indices.items():
    row = {"main_category": category, "n_books": len(idx)}
    for name, pred in preds.items():
        row[name] = balanced_accuracy_score(y[idx], pred[idx])
    rows.append(row)
per_cat = pd.DataFrame(rows).sort_values("n_books", ascending=False).reset_index(drop=True)
print("\n" + per_cat.round(3).to_string(index=False))
per_cat.to_csv(HERE / "eval_per_category.csv", index=False)

lines = [r"\begin{tabular}{lrcc}", r"\toprule",
         r"Category & $n$ & SVM & Random forest \\", r"\midrule"]
for _, r in per_cat.iterrows():
    svm, rf = r["SVM"], r["Random forest"]
    cells = [f"{v:.3f}" if v < max(svm, rf) else rf"\textbf{{{v:.3f}}}" for v in (svm, rf)]
    category = r["main_category"].replace("&", "\\&")
    lines.append(f"{category} & {r['n_books']} & {cells[0]} & {cells[1]} " + r"\\")
lines.append(r"\midrule")
o = overall.set_index("model")["balanced_accuracy"]
lines.append(f"All & {len(y)} & {o['SVM']:.3f} & {o['Random forest']:.3f} " + r"\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(HERE / "eval_per_category.tex").write_text("\n".join(lines))

plot = per_cat.iloc[::-1]
pos = np.arange(len(plot))
h = 0.38
fig, ax = plt.subplots(figsize=(8, 0.32 * len(plot) + 1.5))
for k, name in enumerate(MODELS):
    ax.barh(pos + (0.5 - k) * h, plot[name], height=h - 0.04, color=COLORS[name],
            label=f"{name} (all: {o[name]:.3f})")
ax.axvline(0.5, color="#666666", linestyle="--", linewidth=1)
ax.set_yticks(pos, [f"{c} ({n})" for c, n in zip(plot["main_category"], plot["n_books"])], fontsize=8)
ax.set_xlabel("Balanced accuracy on test books (dashed line = chance)")
ax.set_xlim(0, 1)
ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.set_ylim(-0.6, len(plot) - 0.4)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
fig.tight_layout()
fig.savefig(HERE / "eval_per_category.png", dpi=200)
