"""Command line:

    python -m p4svm demo-20ng                 starter task: SVM on 20 Newsgroups
    python -m p4svm validate [--mode sample]  check the contract files
    python -m p4svm run [--mode sample|full|<dir>] [--quick] [--only ablation,weights]
    python -m p4svm final [--mode full] [--force]     held-out authors, ONCE
    python -m p4svm dashboard [--port 8807]
    python -m p4svm build-mock                rebuild the stand-in files (P1/P2/P3/P5 mocks)
"""
from __future__ import annotations

import argparse
import json
import sys

from . import config


def main(argv=None):
    ap = argparse.ArgumentParser(prog="p4svm", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo-20ng").add_argument("--quick", action="store_true")
    v = sub.add_parser("validate"); v.add_argument("--mode", default="sample")
    r = sub.add_parser("run")
    r.add_argument("--mode", default="sample"); r.add_argument("--quick", action="store_true")
    r.add_argument("--only", default=None, help="comma-separated step names")
    r.add_argument("--n-jobs", type=int, default=-1)
    f = sub.add_parser("final"); f.add_argument("--mode", default="sample"); f.add_argument("--force", action="store_true")
    d = sub.add_parser("dashboard"); d.add_argument("--port", type=int, default=8807); d.add_argument("--host", default="127.0.0.1")
    b = sub.add_parser("build-mock"); b.add_argument("--n-process", type=int, default=4)
    a = ap.parse_args(argv)

    if a.cmd == "demo-20ng":
        from .demo_20ng import main as demo
        demo(out_dir=config.RESULTS_ROOT / "demo", quick=a.quick)
    elif a.cmd == "validate":
        from .contracts import validate_dir
        rep = validate_dir(config.data_dir(a.mode))
        print(json.dumps(rep, indent=2))
        sys.exit(0 if rep["ok"] else 1)
    elif a.cmd == "run":
        from .experiments import Runner
        Runner(a.mode, a.quick, a.n_jobs).run(only=a.only.split(",") if a.only else None)
    elif a.cmd == "final":
        from .experiments import run_final
        print(json.dumps(run_final(a.mode, force=a.force), indent=2))
    elif a.cmd == "dashboard":
        from dashboard.app import create_app
        print(f"P4 dashboard on http://{a.host}:{a.port}")
        create_app().run(host=a.host, port=a.port, debug=False)
    elif a.cmd == "build-mock":
        from mock.build_mock import build
        p = config.PROJECT_DIR
        build(p / "02_repo/bookscraper/dataset.json.gz", p / "03_data/catalog/pg_catalog.csv",
              config.DATA_DIRS["sample"], n_process=a.n_process)


if __name__ == "__main__":
    main()
