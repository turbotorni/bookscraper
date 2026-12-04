"""Paths and run settings. Switching sample -> full data is one change: P4_MODE / --mode."""
from __future__ import annotations

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
P4_DIR = PACKAGE_DIR.parent                     # 05_work/p4_svm
PROJECT_DIR = P4_DIR.parent.parent              # 02807-project

# Where each mode reads the contract files from. "full" = the group's frozen files (Nov 21).
DATA_DIRS = {
    "sample": Path(os.environ.get("P4_SAMPLE_DIR", PROJECT_DIR / "03_data" / "mock_sample")),
    "full": Path(os.environ.get("P4_FULL_DIR", PROJECT_DIR / "03_data" / "full"
                                if (PROJECT_DIR / "03_data" / "full").exists() else P4_DIR / "data" / "full")),
}
DATA_DIRS["full_downloads"] = DATA_DIRS["full"]      # same data, plan v4's downloads label
DATA_DIRS["style_only"] = DATA_DIRS["full"]          # agreed Dec 2: style features only, downloads T/F
DATA_DIRS["style_success"] = DATA_DIRS["full"]       # style features only, the group's success_category
# Which label each mode predicts (an unknown mode/directory uses "naive").
#   team  = the group's success_category      dedup = top/bottom downloads quartile within genre
LABEL_SOURCE = {"sample": "naive", "full": "team", "full_downloads": "dedup", "style_only": "dedup", "style_success": "team"}
RESULTS_ROOT = Path(os.environ.get("P4_RESULTS_DIR", P4_DIR / "results"))

SEED = 2807
C_GRID = [0.0001, 0.001, 0.01, 0.1, 1.0]      # LinearSVC regularisation, tuned in inner CV
BIGRAM_WEIGHT_GRID = [0.3, 1.0, 3.0]        # multiplier on the norm-matched TF-IDF block weight
INNER_SPLITS = 3
N_PERMUTATIONS = {"quick": 30, "full": 500}
THRESHOLDS = [0.10, 0.20, 0.25]
PRIMARY_SET = "all"                          # pre-declared main model (avoids picking the best of many)


def data_dir(mode: str) -> Path:
    if mode in DATA_DIRS:
        return DATA_DIRS[mode]
    return Path(mode)                       # allow an explicit directory


def results_dir(mode: str) -> Path:
    name = mode if mode in DATA_DIRS else Path(mode).name
    return RESULTS_ROOT / name
