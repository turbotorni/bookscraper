from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from data import load_split

HERE = Path(__file__).parent

X, y, labels = load_split("train")
print(f"Training books: {len(y)}, features: {X.shape[1]}, successful: {y.mean():.1%}")

model = make_pipeline(StandardScaler(), SVC(class_weight="balanced"))

param_grid = [
    {"svc__kernel": ["linear"], "svc__C": [0.01, 0.1, 1]},
    {"svc__kernel": ["rbf"], "svc__C": [0.1, 1, 10], "svc__gamma": ["scale", 0.001, 0.01]},
]

search = GridSearchCV(
    model,
    param_grid,
    cv=StratifiedKFold(5, shuffle=True, random_state=0),
    scoring="balanced_accuracy",
    return_train_score=True,
    n_jobs=-1,
)
search.fit(X, y)

cv = pd.DataFrame(search.cv_results_)
cols = ["param_svc__kernel", "param_svc__C", "param_svc__gamma",
        "mean_train_score", "mean_test_score", "std_test_score"]
print(cv[cols].sort_values("mean_test_score", ascending=False).to_string(index=False))
print(f"\nBest: {search.best_params_}  CV balanced accuracy = {search.best_score_:.3f}")

joblib.dump(search.best_estimator_, HERE / "svm_model.joblib")
joblib.dump({"cv_results": search.cv_results_, "best_index": search.best_index_}, HERE / "cv_svm.joblib")
