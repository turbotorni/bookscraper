"""Report figures (PNG, 200 dpi) from a finished Runner. Palette = validated reference palette
(dataviz skill): categorical blue/orange/aqua (<= 3 series), diverging blue<->red for signed
weights, sequential blue for the genre heatmap. One y-axis per chart; recessive grid/axes."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
POS, NEG = "#2a78d6", "#e34948"
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 9,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "axes.titlelocation": "left", "legend.frameon": False,
})


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def ablation(runner):
    df = runner.ablation.sort_values("balanced_accuracy_mean")
    fig, ax = plt.subplots(figsize=(6.2, 0.38 * len(df) + 1.1))
    y = np.arange(len(df))
    ax.barh(y, df["balanced_accuracy_mean"], xerr=df["balanced_accuracy_sd"], height=0.55, color=SERIES[0],
            error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 2})
    ax.set_yticks(y, [f"{m}" + (f"  ({lab})" if lab != m else "") for m, lab in zip(df["model"], df["label"])])
    ax.axvline(0.5, color=MUTED, ls="--", lw=1)
    ax.text(0.5, len(df) - 0.4, " chance", color=MUTED, va="bottom", fontsize=8)
    for yi, v, s in zip(y, df["balanced_accuracy_mean"], df["balanced_accuracy_sd"]):
        ax.text(v + s + 0.008, yi, f"{v:.3f}", va="center", color=INK2, fontsize=8)
    ax.set_xlim(0.3, max(0.85, (df["balanced_accuracy_mean"] + df["balanced_accuracy_sd"]).max() + 0.06))
    ax.set_xlabel("balanced accuracy, mean ± SD over author-grouped folds")
    ax.set_title("Feature-family ablation (R1)")
    ax.grid(axis="y", visible=False)
    _save(fig, runner.figs / "E2_ablation.png")


def genre_heatmap(runner):
    w = runner.per_genre.pivot(index="genre", columns="model", values="balanced_accuracy")
    order = [c for c in runner.ablation["model"] if c in w.columns]
    w = w[order]
    n = runner.per_genre.groupby("genre")["n"].first()
    fig, ax = plt.subplots(figsize=(1.0 * len(order) + 2.6, 0.42 * len(w) + 1.4))
    im = ax.imshow(w.to_numpy(), cmap=SEQ, vmin=0.3, vmax=0.9, aspect="auto")
    ax.set_xticks(range(len(order)), order, rotation=30, ha="right")
    ax.set_yticks(range(len(w)), [f"{g} (n={n[g]})" for g in w.index])
    for i in range(w.shape[0]):
        for j in range(w.shape[1]):
            v = w.iat[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                        color="#ffffff" if v > 0.65 else INK)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("balanced accuracy", color=INK2)
    cb.outline.set_visible(False)
    ax.set_title("Balanced accuracy by genre × feature family (R1)")
    _save(fig, runner.figs / "E2_genre_x_family.png")


def permutation(runner):
    p = runner.summary["permutation"]
    null = np.asarray(p["null"])
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    ax.hist(null, bins=min(30, max(8, len(null) // 10)), color="#86b6ef", edgecolor=SURFACE, linewidth=1)
    ax.axvline(p["observed_balanced_accuracy"], color=SERIES[1], lw=2)
    ax.text(p["observed_balanced_accuracy"], ax.get_ylim()[1] * 0.92,
            f"  observed {p['observed_balanced_accuracy']:.3f}\n  p = {p['p_value']:.3g}", color=INK, fontsize=8, va="top")
    ax.set_xlabel("balanced accuracy with labels shuffled within genre")
    ax.set_ylabel("permutations")
    ax.set_title(f"Permutation test, model '{p['model']}' ({p['n_permutations']} shuffles)")
    _save(fig, runner.figs / "E3_permutation.png")


def threshold(runner):
    df = runner.threshold
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    for i, (name, sub) in enumerate(df.groupby("model", sort=False)):
        sub = sub.sort_values("threshold")
        x = sub["threshold"] * 100
        ax.errorbar(x, sub["balanced_accuracy_mean"], yerr=sub["balanced_accuracy_sd"], color=SERIES[i % 3],
                    lw=2, marker="o", ms=5, capsize=2, label=name)
        ax.text(x.iloc[-1] + 0.4, sub["balanced_accuracy_mean"].iloc[-1], name, color=INK2, fontsize=8, va="center")
    ax.axhline(0.5, color=MUTED, ls="--", lw=1)
    ax.set_xticks([t * 100 for t in sorted(df["threshold"].unique())],
                  [f"top/bottom {int(t * 100)}%" for t in sorted(df["threshold"].unique())])
    ax.set_xlim(df["threshold"].min() * 100 - 2, df["threshold"].max() * 100 + 5)
    ax.set_ylabel("balanced accuracy")
    ax.legend(loc="lower left", fontsize=8)
    ax.set_title("Threshold-gap curve: does the signal grow at the extremes?")
    _save(fig, runner.figs / "E4_threshold.png")


def weights(runner, model="meta+style", k=12):
    if model not in runner.results:
        return
    top = runner.results[model].top_features(k)
    top = top.sort_values("mean_weight")
    fig, ax = plt.subplots(figsize=(6.4, 0.3 * len(top) + 1.2))
    y = np.arange(len(top))
    colors = [POS if v > 0 else NEG for v in top["mean_weight"]]
    ax.barh(y, top["mean_weight"], xerr=top["sd_weight"], color=colors, height=0.6,
            error_kw={"ecolor": INK2, "elinewidth": 0.8, "capsize": 1.5})
    ax.set_yticks(y, [f"{f.split(':', 1)[-1]}  ({s:.0%})" for f, s in zip(top["feature"], top["sign_stability"])])
    ax.axvline(0, color=AXIS, lw=1)
    ax.set_xlabel("mean standardised SVM weight ± SD across folds  (→ popular, ← unpopular)")
    ax.set_title(f"Top weights, model '{model}' (sign stability in brackets) (R2)")
    ax.grid(axis="y", visible=False)
    _save(fig, runner.figs / f"E5_weights_{model.replace('+', '_')}.png")


def make_all(runner):
    for fn in (ablation, genre_heatmap, permutation, threshold, weights):
        try:
            fn(runner)
        except Exception as e:  # noqa: BLE001 - one failing figure must not kill the run
            runner.log(f"figure {fn.__name__} failed: {e}")
