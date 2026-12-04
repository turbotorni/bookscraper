"""End to end: every experiment on the synthetic contract dir, then the dashboard on its output."""
import json

import pytest

from p4svm.experiments import Runner, run_final
from p4svm.report import count_chars


@pytest.fixture(scope="module")
def run_out(contract_dir, tmp_path_factory):
    out = tmp_path_factory.mktemp("results") / "synthetic"
    Runner("synthetic", quick=True, n_jobs=2, out_dir=out, data_dir=contract_dir, log=lambda m: None).run()
    return out


EXPECTED_TABLES = ["data_per_genre", "E1_baselines", "E2_ablation", "E2_genre_x_family",
                   "E4_threshold_curve", "E5_top_meta+style", "E5_top_all", "E5_top_bigrams",
                   "E6_dedup", "E7_rules", "E8_random_vs_grouped", "failure_analysis_top20"]
EXPECTED_FIGS = ["E2_ablation.png", "E2_genre_x_family.png", "E3_permutation.png", "E4_threshold.png",
                 "E5_weights_meta_style.png"]


def test_all_outputs_written(run_out):
    s = json.loads((run_out / "summary.json").read_text())
    for key in ("overview", "baselines", "ablation", "per_genre", "permutation", "threshold",
                "weights", "dedup", "rules", "random_vs_grouped", "failure_analysis", "finished"):
        assert key in s, key
    for t in EXPECTED_TABLES:
        assert (run_out / "tables" / f"{t}.csv").exists(), t
    for f in EXPECTED_FIGS:
        assert (run_out / "figures" / f).stat().st_size > 5_000, f
    assert (run_out / "tables" / "predictions_primary.csv").exists()
    st = json.loads((run_out / "status.json").read_text())
    assert st["state"] == "done" and st["steps_done"] == st["steps_total"]


def test_results_make_sense(run_out):
    s = json.loads((run_out / "summary.json").read_text())
    abl = {r["model"]: r for r in s["ablation"]}
    assert abl["all"]["balanced_accuracy_mean"] > 0.75          # planted signal is found
    assert abl["style"]["balanced_accuracy_mean"] > abl["meta"]["balanced_accuracy_mean"]
    assert s["permutation"]["p_value"] < 0.1
    assert 0.35 < s["permutation"]["null_mean"] < 0.65
    base = {r["model"]: r for r in s["baselines"]}
    assert base["majority class"]["balanced_accuracy_mean"] == pytest.approx(0.5)
    assert s["dedup"]["stats"]["n_groups_multi"] > 0
    assert s["rules"]["n_rules"] == 2 and "leakage_note" in s["rules"]
    assert len(s["threshold"]) == 9
    top_dense = [r["feature"] for r in s["weights"]["dense"]["top"]]
    assert "style:signal_style" in top_dense[:3]


def test_report_draft(run_out):
    text = (run_out / "report_draft.md").read_text()
    assert "technique not taught in the course" in text
    assert "R1, how much style adds" in text and "R4, deduplication" in text
    assert "n/a" not in text.split("## Results")[1].split("**R2")[0]


def test_count_chars_rule():
    assert count_chars("a b\n c\t**d**") == 4


def test_heldout_runs_once(contract_dir, tmp_path):
    r = run_final("synthetic", out_dir=tmp_path, data_dir=contract_dir, n_jobs=1)
    assert r["n_heldout"] > 0 and 0 <= r["balanced_accuracy"] <= 1
    assert r["balanced_accuracy_ci95"][0] <= r["balanced_accuracy"] <= r["balanced_accuracy_ci95"][1]
    with pytest.raises(RuntimeError, match="once"):
        run_final("synthetic", out_dir=tmp_path, data_dir=contract_dir)


def test_minimal_contracts_skip_optional_steps(minimal_contract_dir, tmp_path):
    s = Runner("min", quick=True, n_jobs=1, out_dir=tmp_path / "min", data_dir=minimal_contract_dir,
               log=lambda m: None).run(only=["baselines", "ablation", "dedup", "rules"])
    assert "skipped" in s["dedup"] and "skipped" in s["rules"]


# ---------------------------------------------------------------- dashboard
@pytest.fixture(scope="module")
def client(run_out):
    from dashboard.app import create_app
    app = create_app(results_root=run_out.parent, data_dirs={"synthetic": run_out})
    app.testing = True
    return app.test_client()


def test_dashboard_pages(client):
    r = client.get("/")
    assert r.status_code == 200 and b"P4 SVM Dashboard" in r.data
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/chart.umd.js").status_code == 200


def test_dashboard_api(client):
    runs = client.get("/api/runs").get_json()
    assert runs["runs"][0]["mode"] == "synthetic"
    s = client.get("/api/summary/synthetic").get_json()
    assert s["ablation"] and s["heldout"] is None
    p = client.get("/api/predictions/synthetic?wrong=1").get_json()
    assert all(not r["correct"] for r in p["rows"])
    p2 = client.get("/api/predictions/synthetic?q=book 10").get_json()
    assert p2["n"] >= 1
    w = client.get("/api/weights/synthetic/meta+style?k=5").get_json()
    assert len(w["rows"]) <= 10 and "style" in w["families"]
    assert client.get("/api/weights/synthetic/all?family=bigram&k=3").get_json()["rows"]
    assert "technique" in client.get("/api/report/synthetic").get_json()["markdown"]
    assert client.get("/api/log/synthetic").get_json()["lines"]
    assert client.get("/figures/synthetic/E2_ablation.png").status_code == 200


def test_dashboard_rejects_bad_input(client):
    assert client.get("/api/summary/..%2F..%2Fetc").status_code in (400, 404)
    assert client.get("/api/summary/nope").status_code == 404
    assert client.get("/api/weights/synthetic/..%2Fx").status_code in (400, 404)
    assert client.post("/api/run", json={"mode": "evil"}).status_code == 400
