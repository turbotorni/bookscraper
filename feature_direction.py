from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import pandas as pd
from scipy.stats import ttest_ind

from data import load_split

HERE = Path(__file__).parent
TOP = 20

X, y, labels = load_split("train")
Z = (X - X.mean()) / X.std()

table = pd.DataFrame({
    "difference": Z[y == 1].mean() - Z[y == 0].mean(),
    "p_value": ttest_ind(X[y == 1], X[y == 0]).pvalue,
})
table["significant"] = table["p_value"] < 0.05 / len(table)
table = table.sort_values("difference")
table.to_csv(HERE / "feature_direction.csv", index_label="feature")
print(table.round(4).to_string())
print(f"\nSignificant after Bonferroni: {table['significant'].sum()} of {len(table)}")

top = table.loc[table["difference"].abs().sort_values().index[-TOP:]].sort_values("difference")
colors = ["#2370cd" if d > 0 else "#ec4647" for d in top["difference"]]

fig, ax = plt.subplots(figsize=(10, 8))
ax.barh(top.index, top["difference"], color=colors)
ax.axvline(0, color="#666666", linewidth=0.8)

ax.set_xlabel("Mean difference popular - unpopular (in standard deviations)", fontsize=18)

ax.tick_params(axis="y", labelsize=20)
ax.tick_params(axis="x", labelsize=20)

ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)

ax.legend(
    handles=[
        Patch(color="#2370cd", label="higher in popular books"),
        Patch(color="#ec4647", label="higher in unpopular books")
    ],
    loc="upper left",
    frameon=True,
    fontsize=18
)

fig.tight_layout()
fig.savefig(HERE / "feature_direction.png", dpi=200)

