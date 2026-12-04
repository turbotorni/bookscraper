from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance

from data import load_split

HERE = Path(__file__).parent
MODELS = {"SVM": "svm_model.joblib", "Random forest": "rf_model.joblib"}
COLORS = {"SVM": "#257de0", "Random forest": "#f47230"}
TOP = 15

X, y, labels = load_split("test")

tables = {}
for name, file in MODELS.items():
    result = permutation_importance(joblib.load(HERE / file), X, y, scoring="balanced_accuracy",
                                    n_repeats=20, random_state=0, n_jobs=-1)
    tables[name] = pd.DataFrame({
        "feature": X.columns,
        "importance": result.importances_mean,
        "std": result.importances_std,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    print(f"\n{name}")
    print(tables[name].head(TOP).round(4).to_string(index=False))

pd.concat({name: t.set_index("feature") for name, t in tables.items()}, axis=1).to_csv(
    HERE / "feature_importance.csv")

fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), sharex=True)
for ax, (name, table) in zip(axes, tables.items()):
    top = table.head(TOP).iloc[::-1]
    ax.barh(top["feature"], 100 * top["importance"], xerr=100 * top["std"], color=COLORS[name],
            error_kw={"ecolor": "#666666", "linewidth": 1})
    ax.axvline(0, color="#666666", linewidth=0.8)
    ax.set_title(name)
    ax.set_xlabel("Drop in balanced accuracy when shuffled (pp)")
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
fig.tight_layout()
fig.savefig(HERE / "feature_importance.png", dpi=200)
