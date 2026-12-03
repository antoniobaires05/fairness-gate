import json

import pytest

from ml import compare, ingest_hmda, train
from ml.fairness_eval import GateConfigError
from ml.models import resolve_name


def row(model, role, accuracy, passed):
    return {"model": model, "role": role, "accuracy": accuracy, "gate_passed": passed}


# --- decision rule -------------------------------------------------------------


def test_promotes_passing_challenger_when_champion_fails():
    rows = [row("champ", "champion", 0.87, False), row("fair", "challenger", 0.85, True)]
    decision = compare.decide(rows, "champ", max_accuracy_drop=0.05)
    assert (decision["action"], decision["model"]) == ("promote", "fair")


def test_keeps_champion_when_challenger_too_inaccurate():
    rows = [row("champ", "champion", 0.87, False), row("fair", "challenger", 0.70, True)]
    decision = compare.decide(rows, "champ", max_accuracy_drop=0.05)
    assert (decision["action"], decision["model"]) == ("keep", "champ")
    assert "escalate" in decision["reason"]


def test_never_promotes_a_failing_challenger():
    rows = [row("champ", "champion", 0.80, False), row("accurate", "challenger", 0.95, False)]
    assert compare.decide(rows, "champ", 0.05)["model"] == "champ"


def test_keeps_passing_champion_over_less_accurate_challenger():
    rows = [row("champ", "champion", 0.87, True), row("other", "challenger", 0.86, True)]
    assert compare.decide(rows, "champ", 0.05) ["action"] == "keep"


def test_promotes_more_accurate_passing_challenger():
    rows = [row("champ", "champion", 0.85, True), row("better", "challenger", 0.88, True),
            row("best_but_unfair", "challenger", 0.95, False)]
    assert compare.decide(rows, "champ", 0.05)["model"] == "better"


# --- policy config ---------------------------------------------------------------


def test_repo_policy_loads():
    policy = compare.load_policy(compare.THRESHOLDS_PATH, "hmda")
    assert policy["champion"] == resolve_name("vendor_a")  # the model in ml/model_config.yaml
    assert "vendor_a_mitigated" in policy["challengers"]


# --- the 8-gate grid -------------------------------------------------------------------


def gated_row(model="vendor_a_logreg", role="champion", failing=("equalized_odds_difference@race",)):
    metrics = ["demographic_parity_difference", "equalized_odds_difference"]
    attributes = ["race", "ethnicity", "sex", "age_group"]
    gates = {f"{m}@{a}": {"value": 0.15 if f"{m}@{a}" in failing else 0.05, "ci_lower": 0.0,
                          "ci_upper": 0.2, "passed": f"{m}@{a}" not in failing, "threshold": 0.1}
             for m in metrics for a in attributes}
    return {"model": model, "role": role, "gate_passed": not failing, "gated_metrics": gates}


def test_gate_grid_is_metrics_by_attributes():
    metrics, attributes, cells = compare.gate_grid(gated_row())
    assert metrics == ["demographic_parity_difference", "equalized_odds_difference"]
    assert attributes == ["race", "ethnicity", "sex", "age_group"]
    assert len(cells) == 8


def test_printed_grid_counts_and_marks_failures(capsys):
    compare.print_gates([gated_row()])
    out = capsys.readouterr().out
    assert "7 of 8 gates passed" in out
    assert out.count("PASS") == 7 and "FAIL 0.150 > 0.10" in out
    out.encode("ascii")  # prints on a Windows console


def test_step_summary_written_only_in_github_actions(tmp_path, monkeypatch):
    rows = [gated_row(), gated_row("vendor_a_mitigated", "challenger", failing=())]
    decision = {"action": "promote", "model": "vendor_a_mitigated", "reason": "test"}
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    compare.write_step_summary(rows, decision)  # no-op locally

    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    compare.write_step_summary(rows, decision)
    text = summary.read_text(encoding="utf-8")
    assert "Fairness gate FAILED for champion `vendor_a_logreg`" in text
    assert "8 of 8 gates passed" in text
    assert text.count("❌") == 1 and text.count("✅") == 15


def test_unknown_model_in_policy_rejected(tmp_path):
    path = tmp_path / "t.yaml"
    path.write_text("defaults: {champion: vendor_z, challengers: []}\ndatasets: {hmda: {}}\n")
    with pytest.raises(GateConfigError, match="vendor_z"):
        compare.load_policy(path, "hmda")


# --- end to end (real HMDA file) ---------------------------------------------------


@pytest.mark.skipif(not ingest_hmda.DEFAULT_PATH.exists(), reason="HMDA file not downloaded")
def test_exit_code_follows_champion(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "REPORTS_DIR", tmp_path)
    assert compare.main(["--dataset", "hmda"]) == 1  # vendor A fails on HMDA
    result = json.loads((tmp_path / "hmda" / "comparison.json").read_text())
    vendor_a = resolve_name("vendor_a")
    assert {m["model"] for m in result["models"]} == {vendor_a, "vendor_b_gbm", "vendor_a_mitigated"}
    assert sum(m["role"] == "champion" for m in result["models"]) == 1
    assert (tmp_path / "hmda" / "comparison.csv").exists()
    # one build = one run id, shared by every model's report (the warehouse's DimRun key)
    run = result["run"]
    assert run["champion"] == vendor_a and run["build_passed"] is False
    for m in result["models"]:
        report = json.loads((tmp_path / "hmda" / m["model"] / "fairness_report.json").read_text())
        assert {r["run_id"] for r in report} == {run["run_id"]}
