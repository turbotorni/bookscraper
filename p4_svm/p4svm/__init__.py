"""P4 — linear SVM on stylometric + metadata features (02807 Gutenberg project).

Public entry points:
    run_svm(...)            features in -> grouped-CV metrics, weights, predictions out
    load_dataset(dir)       read the contract files
    build_design(ds, ...)   join them into X / y / groups / folds
    experiments.run_all()   every P4 experiment (R1, R2, R4, R3 parts) -> results/<mode>/
"""
from .contracts import Dataset, load_dataset, validate_dir
from .cv import SVMResult, run_svm
from .design import Design, build_design

__all__ = ["Dataset", "Design", "SVMResult", "build_design", "load_dataset", "run_svm", "validate_dir"]
