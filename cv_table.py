from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from data import load_split

HERE = Path(__file__).parent


def svm_setting(p):
    if p["svc__kernel"] == "linear":
        return f"linear, C={p['svc__C']}"
    return f"RBF, C={p['svc__C']}, gamma={p['svc__gamma']}"


def rf_setting(p):
    return f"depth={p['max_depth']}, leaf={p['min_samples_leaf']}, features={p['max_features']}"


MODELS = {
    "SVM": ("cv_svm.joblib", "svm_model.joblib", svm_setting),
    "Random forest": ("cv_rf.joblib", "rf_model.joblib", rf_setting),
}


def grid_table(cv_file, setting):
    saved = joblib.load(HERE / cv_file)
    res = saved["cv_results"]
    table = pd.DataFrame({
        "setting": [setting(p) for p in res["params"]],
        "train": res["mean_train_score"],
        "cv_mean": res["mean_test_score"],
        "cv_std": res["std_test_score"],
    })
    table["gap"] = table["train"] - table["cv_mean"]
    table["selected"] = table.index == saved["best_index"]
    return table.sort_values("cv_mean", ascending=False).reset_index(drop=True)


def latex_row(cells):
    return " & ".join(cells) + r" \\"


X_test, y_test, _ = load_split("test")

summary = []
lines = [r"\begin{tabular}{llcccc}", r"\toprule",
         latex_row(["Model", "Setting", "Train", "CV (mean $\\pm$ std)", "Gap", ""]), r"\midrule"]

for name, (cv_file, model_file, setting) in MODELS.items():
    table = grid_table(cv_file, setting)
    table.insert(0, "model", name)
    print(f"\n{name}")
    print(table.round(3).to_string(index=False))
    table.to_csv(HERE / f"cv_grid_{model_file.split('_')[0]}.csv", index=False)

    for i, r in table.iterrows():
        mark = r"$\checkmark$" if r["selected"] else ""
        cv = f"{r['cv_mean']:.3f} $\\pm$ {r['cv_std']:.3f}"
        if r["selected"]:
            cv = rf"\textbf{{{r['cv_mean']:.3f}}} $\pm$ {r['cv_std']:.3f}"
        lines.append(latex_row([name if i == 0 else "", r["setting"].replace("gamma", r"$\gamma$"),
                                f"{r['train']:.3f}", cv, f"{r['gap']:.3f}", mark]))
    lines.append(r"\midrule")

    best = table[table["selected"]].iloc[0]
    model = joblib.load(HERE / model_file)
    summary.append({
        "model": name,
        "settings_tried": len(table),
        "selected_setting": best["setting"],
        "train": best["train"],
        "cv_mean": best["cv_mean"],
        "cv_std": best["cv_std"],
        "test": balanced_accuracy_score(y_test, model.predict(X_test)),
    })

lines[-1] = r"\bottomrule"
lines.append(r"\end{tabular}")
(HERE / "cv_grid.tex").write_text("\n".join(lines))

summary = pd.DataFrame(summary)
print("\n" + summary.round(3).to_string(index=False))
summary.to_csv(HERE / "cv_summary.csv", index=False)

lines = [r"\begin{tabular}{llcccc}", r"\toprule",
         latex_row(["Model", "Selected setting", "Settings tried", "Train", "CV (mean $\\pm$ std)", "Test"]),
         r"\midrule"]
for _, r in summary.iterrows():
    lines.append(latex_row([r["model"], r["selected_setting"].replace("gamma", r"$\gamma$"), str(r["settings_tried"]),
                            f"{r['train']:.3f}", f"{r['cv_mean']:.3f} $\\pm$ {r['cv_std']:.3f}", f"{r['test']:.3f}"]))
lines += [r"\bottomrule", r"\end{tabular}"]
(HERE / "cv_summary.tex").write_text("\n".join(lines))
