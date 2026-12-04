"""Local P4 dashboard (Flask). Reads results/<mode>/ written by `python -m p4svm run`.

    python -m p4svm dashboard          -> http://127.0.0.1:8807

Read-only except for POST /api/run, which starts an experiment run in a subprocess. The held-out
evaluation is deliberately NOT exposed here (it must be run once, on purpose, from the CLI).
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pandas as pd
from flask import Flask, abort, jsonify, render_template, request, send_from_directory

from p4svm import config
from p4svm.contracts import validate_dir

HERE = Path(__file__).resolve().parent


def create_app(results_root: Path | None = None, data_dirs: dict | None = None) -> Flask:
    app = Flask(__name__, template_folder=str(HERE / "templates"), static_folder=str(HERE / "static"))
    root = Path(results_root) if results_root else config.RESULTS_ROOT
    dirs = dict(data_dirs) if data_dirs else dict(config.DATA_DIRS)
    state = {"proc": None, "mode": None, "lock": threading.Lock()}

    def mode_dir(mode: str) -> Path:
        # only plain names; never paths from the browser
        if not mode.replace("_", "").replace("-", "").isalnum():
            abort(400, "bad mode")
        d = root / mode
        if not d.is_dir():
            abort(404, f"no results for mode '{mode}'")
        return d

    def read_json(p: Path):
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def externally_running(mode_name: str) -> bool:
        """A run started from the terminal: status says running and was updated recently."""
        s = read_json(root / mode_name / "status.json")
        if not s or s.get("state") != "running":
            return False
        try:
            age = time.time() - time.mktime(time.strptime(s["updated"], "%Y-%m-%d %H:%M:%S"))
        except (KeyError, ValueError):
            return False
        return age < 900

    def any_running() -> tuple[bool, str | None]:
        if state["proc"] is not None and state["proc"].poll() is None:
            return True, state["mode"]
        for m in dirs:
            if externally_running(m):
                return True, m
        return False, None

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/runs")
    def runs():
        out = []
        if root.exists():
            for d in sorted(p for p in root.iterdir() if p.is_dir() and (p / "summary.json").exists()):
                s = read_json(d / "summary.json") or {}
                out.append({"mode": d.name, "finished": s.get("finished"),
                            "is_mock": s.get("overview", {}).get("is_mock"),
                            "quick": s.get("overview", {}).get("quick"),
                            "status": read_json(d / "status.json")})
        modes = {m: {"data_dir": str(p), "exists": Path(p).exists()} for m, p in dirs.items()}
        running, running_mode = any_running()
        return jsonify({"runs": out, "data_modes": modes, "running": running, "running_mode": running_mode})

    @app.get("/api/summary/<mode>")
    def summary(mode):
        s = read_json(mode_dir(mode) / "summary.json")
        if s is None:
            abort(404)
        s["heldout"] = read_json(mode_dir(mode) / "heldout.json")
        return jsonify(s)

    @app.get("/api/status/<mode>")
    def status(mode):
        d = root / mode
        s = read_json(d / "status.json") if d.is_dir() else None
        running, running_mode = any_running()
        return jsonify({"status": s, "running": running and running_mode == mode})

    @app.get("/api/log/<mode>")
    def log(mode):
        p = root / mode / "run.log"
        n = min(int(request.args.get("tail", 200)), 2000)
        lines = p.read_text(encoding="utf-8").splitlines()[-n:] if p.exists() else []
        return jsonify({"lines": lines})

    @app.get("/api/predictions/<mode>")
    def predictions(mode):
        p = mode_dir(mode) / "tables" / "predictions_primary.csv"
        if not p.exists():
            abort(404)
        df = pd.read_csv(p)
        q = request.args.get("q", "").strip().lower()
        genre = request.args.get("genre", "")
        if q:
            df = df[df["title"].str.lower().str.contains(q, regex=False, na=False)
                    | df["author"].str.lower().str.contains(q, regex=False, na=False)]
        if genre:
            df = df[df["genre"] == genre]
        if request.args.get("wrong") == "1":
            df = df[~df["correct"]]
        sort = request.args.get("sort", "confidence")
        if sort in df.columns:
            df = df.sort_values(sort, ascending=request.args.get("asc") == "1")
        return jsonify({"n": int(len(df)), "rows": json.loads(df.head(500).to_json(orient="records"))})

    @app.get("/api/weights/<mode>/<model>")
    def weights(mode, model):
        safe = model.replace("+", "").replace("-", "").replace("_", "")
        if not safe.isalnum():
            abort(400)
        p = mode_dir(mode) / "tables" / f"E5_weights_{model}.csv"
        if not p.exists():
            abort(404)
        df = pd.read_csv(p)
        fam = request.args.get("family", "")
        if fam:
            df = df[df["family"] == fam]
        q = request.args.get("q", "").strip().lower()
        if q:
            df = df[df["feature"].str.lower().str.contains(q, regex=False)]
        k = min(int(request.args.get("k", 15)), 200)
        top = pd.concat([df.nlargest(k, "mean_weight"), df.nsmallest(k, "mean_weight")]).drop_duplicates("feature")
        return jsonify({"families": sorted(pd.read_csv(p)["family"].dropna().unique().tolist()),
                        "rows": json.loads(top.sort_values("mean_weight", ascending=False).to_json(orient="records"))})

    @app.get("/api/report/<mode>")
    def report(mode):
        p = mode_dir(mode) / "report_draft.md"
        return jsonify({"markdown": p.read_text(encoding="utf-8") if p.exists() else ""})

    @app.get("/api/validate/<mode>")
    def validate(mode):
        if mode not in dirs:
            abort(404)
        if not Path(dirs[mode]).exists():
            return jsonify({"directory": str(dirs[mode]), "ok": False, "files": {}, "missing_dir": True})
        return jsonify(validate_dir(dirs[mode]))

    @app.get("/api/demo")
    def demo():
        return jsonify(read_json(root / "demo" / "demo_20ng.json"))

    @app.get("/figures/<mode>/<path:name>")
    def figure(mode, name):
        return send_from_directory(mode_dir(mode) / "figures", name)

    @app.post("/api/run")
    def run():
        body = request.get_json(silent=True) or {}
        mode = body.get("mode", "sample")
        if mode not in dirs:
            abort(400, "unknown mode")
        if not Path(dirs[mode]).exists():
            return jsonify({"ok": False, "error": f"data directory for '{mode}' does not exist yet"}), 409
        with state["lock"]:
            running, running_mode = any_running()
            if running:
                return jsonify({"ok": False, "error": f"a run ({running_mode}) is already in progress"}), 409
            cmd = [sys.executable, "-m", "p4svm", "run", "--mode", mode]
            if body.get("quick"):
                cmd.append("--quick")
            state["proc"] = subprocess.Popen(cmd, cwd=str(config.P4_DIR), stdout=subprocess.DEVNULL,
                                             stderr=subprocess.DEVNULL)
            state["mode"] = mode
        return jsonify({"ok": True, "cmd": " ".join(cmd[1:])})

    return app
