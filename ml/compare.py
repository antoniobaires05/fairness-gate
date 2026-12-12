"""Champion vs. challenger: train every configured model on the same split, run the
fairness gate on each, and recommend whether to keep or replace the champion.

Usage:
    python -m ml.compare [--dataset hmda] [--champion NAME] [--thresholds PATH]

Champion, challengers and max_accuracy_drop come from ml/fairness_thresholds.yaml;
"vendor_a" there means the model configured in ml/model_config.yaml.
A challenger is recommended only if it passes the gate AND its accuracy is within
max_accuracy_drop of the champion's; among those, the most accurate wins.

A degenerate model -- one that approves more than max_approval_rate (or fewer than
1 - max_approval_rate) of applicants, or ranks them with AUC below min_auc -- fails the
gate whatever its fairness gaps are: approving everyone makes every group's error
rates equal, so it would otherwise pass every fairness gate (docs/METHODOLOGY.md s18).

Writes ml/reports/<dataset>/comparison.json and comparison.csv (one row per model),
plus each model's predictions.csv and fairness_report.json. Prints each model's gate
grid (gated metric x protected attribute, PASS/FAIL); in GitHub Actions the same grid
goes to the run's job summary page.

Exit code is the CHAMPION's gate result (0 pass, 1 fail, 2 config error): the build
reflects the model actually in production. Challenger results are advisory.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

from ml import ingest, train
from ml.fairness_eval import (
    THRESHOLDS_PATH,
    GateConfigError,
    format_failure,
    load_thresholds,
    new_run_id,
    run_gate,
)
from ml.config import ConfigError, load_model_config
from ml.models import MODELS, build_model, resolve_name

DEFAULT_DATASET = "hmda"


def load_policy(path: Path, dataset: str, config=None) -> dict:
    """Champion/challenger settings: defaults merged with the dataset's section, with
    model names resolved to their report names ("vendor_a" -> "vendor_a_<algo>")."""
    raw = yaml.safe_load(Path(path).read_text()) or {}
    merged = {**(raw.get("defaults") or {}), **((raw.get("datasets") or {}).get(dataset) or {})}
    policy = {
        "champion": merged.get("champion"),
        "challengers": list(merged.get("challengers") or []),
        "max_accuracy_drop": float(merged.get("max_accuracy_drop", 0.0)),
        "max_approval_rate": float(merged.get("max_approval_rate", 0.99)),
        "min_auc": float(merged.get("min_auc", 0.55)),
    }
    try:
        policy["champion"] = resolve_name(policy["champion"], config)
        policy["challengers"] = [resolve_name(m, config) for m in policy["challengers"]]
    except ValueError as e:
        raise GateConfigError(f"{path}: {e}") from None
    return policy


def degenerate_reasons(summary: dict, policy: dict) -> list[str]:
    """Why a model is useless however its fairness gaps look, else []. A model that
    approves (or denies) almost everyone has near-equal error rates in every group, so
    it passes every fairness gate while making no real decisions."""
    rate, auc = summary["approval_rate"], summary["roc_auc"]
    hi, min_auc = policy["max_approval_rate"], policy["min_auc"]
    reasons = []
    if rate > hi:
        reasons.append(f"DEGENERATE: approves {rate:.1%} of applicants (max {hi:.0%}) -- "
                       "equal error rates from approving everyone is not fairness")
    elif rate < 1 - hi:
        reasons.append(f"DEGENERATE: approves {rate:.1%} of applicants (min {1 - hi:.0%}) -- "
                       "equal error rates from denying everyone is not fairness")
    if auc < min_auc:
        reasons.append(f"DEGENERATE: AUC {auc:.3f} < {min_auc:.2f} -- "
                       "the model barely ranks applicants better than chance")
    return reasons


# Reader-facing names. The code keeps the industry terms (champion = the model in use,
# challengers = the alternatives) and the vendor_* report names; people see Model 1-3.
ROLE_WORD = {"champion": "baseline", "challenger": "alternative"}


def display_name(model: str) -> str:
    """'vendor_a_logreg' -> 'Model 1 (vendor_a_logreg)'; unknown names pass through."""
    if model == "vendor_b_gbm":
        n = 2
    elif model == "vendor_a_mitigated":
        n = 3
    elif model.startswith("vendor_a_"):
        n = 1
    else:
        return model
    return f"Model {n} ({model})"


def decide(rows: list[dict], champion: str, max_accuracy_drop: float) -> dict:
    """Pick the recommendation from per-model summary rows."""
    by_name = {r["model"]: r for r in rows}
    champ = by_name[champion]
    floor = champ["accuracy"] - max_accuracy_drop
    eligible = [r for r in rows if r["role"] == "challenger" and r["gate_passed"]
                and r["accuracy"] >= floor]
    best = max(eligible, key=lambda r: r["accuracy"], default=None)

    if best is None:
        reason = ("baseline passes the gate; no alternative qualifies" if champ["gate_passed"]
                  else "baseline FAILS the gate, but no alternative both passes and stays within "
                       f"{max_accuracy_drop:.0%} accuracy -- escalate for review")
        return {"action": "keep", "model": champion, "reason": reason}
    if champ["gate_passed"] and champ["accuracy"] >= best["accuracy"]:
        return {"action": "keep", "model": champion,
                "reason": "baseline passes the gate and is at least as accurate as any passing alternative"}
    why = "baseline fails the gate" if not champ["gate_passed"] else "more accurate and also passes"
    return {"action": "promote", "model": best["model"],
            "reason": f"{why}; {display_name(best['model'])} passes with accuracy {best['accuracy']:.3f} "
                      f"(baseline {champ['accuracy']:.3f}, floor {floor:.3f})"}


def compare(dataset_name: str, thresholds_path: Path = THRESHOLDS_PATH,
            champion: str | None = None) -> tuple[list[dict], dict]:
    config = load_model_config()
    thresholds = load_thresholds(thresholds_path, dataset_name)
    policy = load_policy(thresholds_path, dataset_name, config)
    try:
        champion = resolve_name(champion, config) if champion else policy["champion"]
    except ValueError as e:
        raise GateConfigError(str(e)) from None
    # When the champion is overridden, the configured champion becomes a challenger.
    candidates = [policy["champion"], *policy["challengers"]]
    challengers = [m for m in dict.fromkeys(candidates) if m != champion]

    dataset = ingest.load_dataset(dataset_name, config)
    run_id = new_run_id()  # shared by every model in this build
    rows = []
    for role, name in [("champion", champion), *[("challenger", m) for m in challengers]]:
        predictions = train.run(dataset, name)
        report = train.predictions_path(dataset_name, name).parent / "fairness_report.json"
        records, failures = run_gate(predictions, thresholds, report, dataset_name, name, run_id)
        gated = {r["metric"] + "@" + r["attribute"]: r for r in records if r["gated"]}
        summary = train.summarize(predictions)
        degenerate = degenerate_reasons(summary, policy)
        rows.append({
            "run_id": run_id,
            "dataset": dataset_name,
            "model": name,
            "role": role,
            "description": build_model(name, dataset, config=config).description,
            **summary,
            # A degenerate model fails the gate even if every fairness gap is in limits.
            "gate_passed": not failures and not degenerate,
            "degenerate": bool(degenerate),
            "n_failures": len(failures) + len(degenerate),
            "failures": [format_failure(f) for f in failures] + degenerate,
            "gated_metrics": {k: {"value": r["value"], "ci_lower": r["ci_lower"],
                                  "ci_upper": r["ci_upper"], "passed": r["passed"],
                                  "threshold": r["threshold"]}
                              for k, r in gated.items()},
        })
    return rows, decide(rows, champion, policy["max_accuracy_drop"])


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], capture_output=True, text=True, timeout=10,
                             cwd=Path(__file__).resolve().parents[1])
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def build_info(rows: list[dict], dataset_name: str) -> dict:
    """Who/what/when for this build -- becomes a row in the warehouse's DimRun."""
    champ = next(r for r in rows if r["role"] == "champion")
    return {
        "run_id": champ["run_id"],
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": dataset_name,
        "champion": champ["model"],
        "build_passed": champ["gate_passed"],
        "commit_sha": os.environ.get("GITHUB_SHA") or _git("rev-parse", "HEAD"),
        "branch": os.environ.get("GITHUB_REF_NAME") or _git("rev-parse", "--abbrev-ref", "HEAD"),
        "trigger": os.environ.get("GITHUB_EVENT_NAME", "local"),
    }


def write_outputs(rows: list[dict], decision: dict, dataset_name: str) -> Path:
    out_dir = train.REPORTS_DIR / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)
    for r in rows:
        r["recommended"] = r["model"] == decision["model"]
    payload = {"run": build_info(rows, dataset_name), "decision": decision, "models": rows}
    (out_dir / "comparison.json").write_text(json.dumps(payload, indent=2))
    flat = []
    for r in rows:
        row = {k: v for k, v in r.items() if k not in ("failures", "gated_metrics")}
        for key, m in r["gated_metrics"].items():
            row[key] = m["value"]
        flat.append(row)
    pd.DataFrame(flat).to_csv(out_dir / "comparison.csv", index=False)
    return out_dir


def gate_grid(row: dict) -> tuple[list[str], list[str], dict]:
    """(metrics, attributes, {(metric, attribute): gate}) from a model's summary row,
    in the order they were gated."""
    cells = {tuple(k.split("@", 1)): v for k, v in row["gated_metrics"].items()}
    metrics = list(dict.fromkeys(m for m, _ in cells))
    attributes = list(dict.fromkeys(a for _, a in cells))
    return metrics, attributes, cells


def _cell(gate: dict | None, passed_mark: str, failed_mark: str) -> str:
    if gate is None:
        return "n/a"
    if gate["passed"]:
        return f"{passed_mark} {gate['value']:.3f}"
    return f"{failed_mark} {gate['value']:.3f} > {gate['threshold']:.2f}"


def _headline(row: dict) -> str:
    _, _, cells = gate_grid(row)
    passed = sum(bool(g["passed"]) for g in cells.values())
    flag = (f" -- DEGENERATE (approves {row['approval_rate']:.1%}, AUC {row['roc_auc']:.3f}): fails"
            if row.get("degenerate") else "")
    role = ROLE_WORD.get(row["role"], row["role"])
    return f"{display_name(row['model'])}, {role}: {passed} of {len(cells)} gates passed{flag}"


def print_gates(rows: list[dict]) -> None:
    """One grid per model: gated metric x protected attribute. ASCII only, so it prints
    on a Windows console too."""
    for r in rows:
        metrics, attributes, cells = gate_grid(r)
        print(f"\n{_headline(r)}")
        print(f"  {'':30s}" + "".join(f"{a:>20s}" for a in attributes))
        for m in metrics:
            line = "".join(f"{_cell(cells.get((m, a)), 'PASS', 'FAIL'):>20s}" for a in attributes)
            print(f"  {m:30s}{line}")


def gate_summary_markdown(rows: list[dict], decision: dict) -> str:
    """The same grids as Markdown, for the GitHub Actions job summary."""
    champ = next(r for r in rows if r["role"] == "champion")
    verdict = "passed" if champ["gate_passed"] else "FAILED"
    out = [f"## Fairness gate {verdict} for the baseline, {display_name(champ['model'])}", "",
           f"**Decision:** {decision['action']} {display_name(decision['model'])} -- {decision['reason']}", ""]
    for r in rows:
        metrics, attributes, cells = gate_grid(r)
        out += [f"### {_headline(r)}", "",
                "| gate | " + " | ".join(attributes) + " |",
                "|---|" + "---|" * len(attributes)]
        for m in metrics:
            out.append(f"| {m} | " + " | ".join(
                _cell(cells.get((m, a)), "✅", "❌") for a in attributes) + " |")
        out.append("")
    return "\n".join(out)


def write_step_summary(rows: list[dict], decision: dict) -> None:
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(gate_summary_markdown(rows, decision) + "\n")


def print_table(rows: list[dict], decision: dict) -> None:
    print(f"\n{'model':22s} {'role':11s} {'accuracy':>8s} {'auc':>6s} {'approve':>7s}  gate")
    for r in rows:
        gate = "PASS" if r["gate_passed"] else f"FAIL ({r['n_failures']})"
        print(f"{r['model']:22s} {ROLE_WORD.get(r['role'], r['role']):11s} {r['accuracy']:8.3f} {r['roc_auc']:6.3f} "
              f"{r['approval_rate']:7.3f}  {gate}")
    for r in rows:
        for line in r["failures"]:
            print(f"  [{r['model']}] {line}")
    print(f"\nDECISION: {decision['action'].upper()} {display_name(decision['model'])} -- {decision['reason']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Baseline vs. alternatives (champion vs. challengers) fairness comparison.")
    parser.add_argument("--dataset", choices=ingest.DATASET_NAMES, default=DEFAULT_DATASET)
    parser.add_argument("--champion", default=None,
                        help=f"override the champion (baseline model) from the thresholds file ({', '.join(MODELS)})")
    parser.add_argument("--thresholds", type=Path, default=THRESHOLDS_PATH)
    args = parser.parse_args(argv)
    try:
        rows, decision = compare(args.dataset, args.thresholds, args.champion)
    except (GateConfigError, ConfigError) as e:
        print(f"ERROR {e}", file=sys.stderr)
        return 2

    out_dir = write_outputs(rows, decision, args.dataset)
    print_gates(rows)
    print_table(rows, decision)
    write_step_summary(rows, decision)
    print(f"wrote {out_dir / 'comparison.json'} and comparison.csv")
    champ = next(r for r in rows if r["role"] == "champion")
    if not champ["gate_passed"]:
        print(f"fairness gate FAILED for the baseline, {display_name(champ['model'])}", file=sys.stderr)
        return 1
    print(f"fairness gate passed for the baseline, {display_name(champ['model'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
