# Fairness Gates — Project Guide

Senior capstone (CSC 499, Fall 2026). A CI/CD pipeline that audits a credit-approval
ML model for fairness and **fails the build** when a fairness metric crosses its threshold.
The pipeline is the product; the model is intentionally simple.

## Stack
- Python 3.12+ (pinned numpy needs it), pandas, scikit-learn, Fairlearn, pytest. **No TensorFlow / TFMA / TF fairness libs.**
- GitHub Actions for CI. Azure SQL (star schema, `mssql-python` driver), Power BI Desktop for the dashboard (native Azure SQL; Tableau Public cannot connect to it). Later: Azure Blob Storage.
- Developer is on Windows (PowerShell, `.venv\Scripts\activate`). CI runs on ubuntu-latest.

## Layout
- `ml/ingest.py` — the `Dataset` contract (cleaned frame + feature lists + protected columns) and `load_dataset(name)`.
- `ml/ingest_hmda.py` — HMDA cleaning (row scope, leakage removal, features, protected attributes), plus `FEATURE_CATALOG` (raw columns allowed as features) and `BLOCKED_COLUMNS` (protected / leakage / race-proxy / lender-process columns, each with a reason). Every keep/drop decision is explained in `docs/hmda_data_decisions.md`. All dataset-specific logic lives in the ingest layer.
- `ml/model_config.yaml` — **the inputs of a model run**: HMDA file, feature columns, Model 1's algorithm and hyperparameters (internally "Vendor A"). Local runs and CI both read it; change it and push to start a run. The seed is not configurable.
- `ml/config.py` — loads and validates `model_config.yaml` (one `ConfigError` listing every problem, exit code 2). `ALGORITHMS` registry: `logistic_regression`, `random_forest`; adding an algorithm is one entry.
- `ml/models.py` — common `CreditModel` interface and the three models. Readers see them as Model 1–3; the code keeps the internal names: **Model 1** `vendor_a` (the configured model and the baseline, `champion` in code; reports name it `vendor_a_<algo>`, e.g. `vendor_a_logreg`), **Model 2** `vendor_b_gbm` (gradient-boosted trees, an alternative), **Model 3** `vendor_a_mitigated` (Model 1 + Fairlearn ThresholdOptimizer, an alternative).
- `ml/train.py` — train one model on one dataset, fixed seed and split, write `ml/reports/<dataset>/<model>/predictions.csv`.
- `ml/fairness_eval.py` — Fairlearn metrics per protected attribute with 95% confidence intervals → `fairness_report.json` next to the predictions; exit code 1 if any threshold is violated, printing which metric + attribute + groups failed.
- `ml/confidence.py` — Wilson intervals for group rates, stratified bootstrap for gaps.
- `ml/compare.py` — baseline vs. alternatives (champion vs. challenger in code): trains every configured model, gates each, recommends keep/promote; prints each model's 8-gate grid (2 gated metrics × 4 attributes) and writes it to the GitHub Actions job summary; exit code = the baseline's gate result.
- `ml/fairness_thresholds.yaml` — client-editable thresholds, group-size rules, baseline/alternatives (champion/challenger) policy, per dataset (do not hardcode thresholds in Python).
- `ml/tests/` — unit tests for ingest, models, metric and CI code (pytest). The gate itself is the exit code, not a pytest test.
- `warehouse/schema.sql` — star schema: `FactFairnessAudit` (grain: build x dataset x model x group x metric, with CI bounds), `FactModelEvaluation`, dimensions with surrogate keys, Power BI views.
- `warehouse/etl.py` — loads a build's reports: dimensions first (MERGE), then facts replaced per build (no duplicates on re-run). Connection string from `FAIRNESS_SQL_CONNECTION_STRING` (GitHub Secret).
- `docs/azure_setup.md`, `docs/powerbi_dashboard.md` — setup and dashboard build steps.
- `web/build.py`, `web/template.html` — public results page (pandas + Plotly) built from `ml/reports/`, deployed to GitHub Pages by CI. See `docs/website.md`.
- `docs/METHODOLOGY.md` — **read first when resuming**: full project record (pipeline, models and math, decisions, errors and fixes, commits, results, open items).
- `pipeline/run_gate.js` — Node orchestration/summary (later).
- `data/` — gitignored, except the pinned `data/raw/hmda/hmda_2024_DE.csv` (committed on purpose so results reproduce; SHA-256 checked in CI). Don't commit other datasets.

## Dataset
**HMDA, one state and one year** (from the FFIEC/CFPB Data Browser) is the only dataset; the file is chosen by `dataset_file` in `ml/model_config.yaml` (currently Delaware 2024, `hmda_2024_DE.csv`). Approved = `action_taken` 1 or 2, denied = 3; drop 4 withdrawn, 5 incomplete, 6 purchased, 7/8 preapproval. Adding or swapping a dataset should only touch the ingest layer (`ml/ingest.py` + `ml/ingest_hmda.py`). The file is committed and CI checks its SHA-256 (`HMDA_SHA256` in the workflow); to change data, replace the file and update the hash and `dataset_file` together.

South German Credit was the early prototype and was removed from the pipeline on 2026-10-16 to keep the project to one dataset (it is still in git history). Do not reintroduce it.

## Metrics (per protected attribute)
- `demographic_parity_difference`, `equalized_odds_difference` (Fairlearn) — gated: 2 metrics × 4 attributes = **8 gates** per model. Equalized odds gates both the true-positive-rate gap (equal opportunity) and the false-positive-rate gap; say "equalized odds", not "equal opportunity".
- accuracy, precision, recall, selection rate per group — recorded, not gated.
- Report JSON should be one record per metric × group × run (it feeds the warehouse fact table later).

## Conventions
- Small, focused commits with clear messages (`feat:`, `fix:`, `test:`, `ci:`, `docs:`).
- Fixed seeds everywhere (requirement 17: reproducibility). Pin versions in `ml/requirements.txt`.
- No credentials in source — use GitHub Secrets / Azure Key Vault.
- Run `pytest ml/tests warehouse/tests` before committing.
