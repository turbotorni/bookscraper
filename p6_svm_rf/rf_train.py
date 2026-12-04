from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from data import load_split

HERE = Path(__file__).parent

X, y, labels = load_split("train")
print(f"Training books: {len(y)}, features: {X.shape[1]}, successful: {y.mean():.1%}")

model = RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=0)

param_grid = {
    "max_depth": [None, 10, 5],
    "min_samples_leaf": [1, 5, 20],
    "max_features": ["sqrt", 0.3],
}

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
cols = ["param_max_depth", "param_min_samples_leaf", "param_max_features",
        "mean_train_score", "mean_test_score", "std_test_score"]
print(cv[cols].sort_values("mean_test_score", ascending=False).to_string(index=False))
print(f"\nBest: {search.best_params_}  CV balanced accuracy = {search.best_score_:.3f}")

joblib.dump(search.best_estimator_, HERE / "rf_model.joblib")
joblib.dump({"cv_results": search.cv_results_, "best_index": search.best_index_}, HERE / "cv_rf.joblib")
