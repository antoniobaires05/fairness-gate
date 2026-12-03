import copy

import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from ml import config, ingest_hmda
from ml.config import ConfigError, parse, validate

DEFAULT_FEATURES = list(ingest_hmda.FEATURE_CATALOG)

VALID = {
    "dataset_file": "hmda_2024_DE.csv",
    "features": DEFAULT_FEATURES,
    "model": {"algorithm": "logistic_regression",
              "hyperparameters": {"C": 1.0, "max_iter": 2000, "class_weight": None}},
}


def with_(**changes):
    raw = copy.deepcopy(VALID)
    for key, value in changes.items():
        if key == "hp":
            raw["model"]["hyperparameters"] = value
        elif key == "algorithm":
            raw["model"]["algorithm"] = value
        else:
            raw[key] = value
    return raw


def errors_for(**changes):
    return validate(with_(**changes))


# --- the repo's config ------------------------------------------------------------


def test_repo_config_is_valid():
    cfg = config.load_model_config()
    assert cfg.algorithm in config.ALGORITHMS
    assert cfg.dataset_path.parent == ingest_hmda.DATA_DIR


def test_default_features_reproduce_the_original_eleven():
    features = [ingest_hmda.FEATURE_CATALOG[c] for c in VALID["features"]]
    assert sorted(features) == sorted(ingest_hmda.NUMERIC_FEATURES + ingest_hmda.CATEGORICAL_FEATURES)


def test_valid_config_parses_and_fills_defaults():
    cfg = parse(with_(hp={"C": 0.5}))
    assert cfg.hyperparameters == {"C": 0.5, "max_iter": 2000, "class_weight": None}
    model = cfg.estimator(seed=42)
    assert isinstance(model, LogisticRegression)
    assert (model.C, model.random_state) == (0.5, 42)


# --- feature leakage and protected-attribute rules ----------------------------------

PROTECTED_RAW = ["derived_race", "derived_ethnicity", "derived_sex", "applicant_age",
                 "applicant_age_above_62", "applicant_race-1", "applicant_race-5",
                 "co-applicant_race-1", "applicant_ethnicity-1", "applicant_sex",
                 "co-applicant_sex", "applicant_sex_observed"]
LEAKAGE_RAW = ["action_taken", "denial_reason-1", "denial_reason-2", "denial_reason-3",
               "denial_reason-4", "interest_rate", "rate_spread", "total_loan_costs",
               "total_points_and_fees", "origination_charges", "discount_points",
               "lender_credits", "purchaser_type", "hoepa_status"]
PROXY_RAW = ["census_tract", "county_code", "derived_msa-md", "tract_minority_population_percent",
             "tract_to_msa_income_percentage"]


@pytest.mark.parametrize("column", PROTECTED_RAW)
def test_protected_attributes_rejected(column):
    errors = errors_for(features=DEFAULT_FEATURES + [column])
    assert any(column in e and "protected attribute" in e for e in errors), errors


@pytest.mark.parametrize("column", LEAKAGE_RAW)
def test_leakage_columns_rejected(column):
    errors = errors_for(features=DEFAULT_FEATURES + [column])
    assert any(column in e and "leakage" in e for e in errors), errors


@pytest.mark.parametrize("column", PROXY_RAW)
def test_race_proxies_rejected(column):
    errors = errors_for(features=[column])
    assert any(column in e and "race proxy" in e for e in errors), errors


def test_no_catalog_feature_is_blocked():
    """The allow-list and the block-list must never overlap."""
    for column in ingest_hmda.FEATURE_CATALOG:
        assert ingest_hmda.blocked_reason(column) is None, column


def test_no_catalog_feature_is_a_protected_audit_column():
    assert set(ingest_hmda.FEATURE_CATALOG.values()).isdisjoint(ingest_hmda.PROTECTED + ["approved"])


def test_unknown_column_rejected():
    errors = errors_for(features=["favorite_color"])
    assert any("favorite_color" in e and "not in the feature catalog" in e for e in errors)


@pytest.mark.parametrize("features", [[], None, "income"])
def test_features_must_be_a_non_empty_list(features):
    assert any(e.startswith("features:") for e in errors_for(features=features))


def test_duplicate_feature_rejected():
    assert any("more than once" in e for e in errors_for(features=["income", "income"]))


def test_every_problem_is_reported_at_once():
    raw = with_(features=["denial_reason-1", "derived_race"], hp={"C": -1})
    with pytest.raises(ConfigError) as exc:
        parse(raw)
    message = str(exc.value)
    for expected in ("denial_reason-1", "derived_race", "model.hyperparameters.C"):
        assert expected in message


# --- algorithm and hyperparameters ----------------------------------------------------


def test_unknown_algorithm_rejected():
    errors = errors_for(algorithm="neural_net")
    assert any("model.algorithm" in e and "neural_net" in e for e in errors)


@pytest.mark.parametrize("hp, field", [
    ({"C": 0}, "C"),                      # below the minimum
    ({"C": "strong"}, "C"),               # wrong type
    ({"max_iter": 2.5}, "max_iter"),      # integer required
    ({"max_iter": True}, "max_iter"),     # booleans are not numbers
    ({"class_weight": "heavy"}, "class_weight"),
    ({"n_estimators": 100}, "n_estimators"),  # a random-forest parameter on logistic regression
])
def test_bad_logistic_regression_hyperparameters_rejected(hp, field):
    errors = errors_for(hp=hp)
    assert any(f"model.hyperparameters.{field}" in e for e in errors), errors


def test_random_forest_accepts_unlimited_depth():
    cfg = parse(with_(algorithm="random_forest",
                      hp={"n_estimators": 50, "max_depth": None, "min_samples_leaf": 3,
                          "class_weight": "balanced"}))
    model = cfg.estimator(seed=42)
    assert isinstance(model, RandomForestClassifier)
    assert (model.n_estimators, model.max_depth, model.min_samples_leaf) == (50, None, 3)
    assert model.random_state == 42


@pytest.mark.parametrize("hp, field", [
    ({"n_estimators": 0}, "n_estimators"),
    ({"max_depth": 0}, "max_depth"),
    ({"min_samples_leaf": -2}, "min_samples_leaf"),
    ({"C": 1.0}, "C"),
])
def test_bad_random_forest_hyperparameters_rejected(hp, field):
    errors = errors_for(algorithm="random_forest", hp=hp)
    assert any(f"model.hyperparameters.{field}" in e for e in errors), errors


def test_seed_is_not_configurable():
    errors = validate({**VALID, "seed": 7})
    assert any("seed" in e and "not configurable" in e for e in errors)


# --- dataset file ------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["../secrets.csv", "..\\x.csv", "sub/hmda.csv", "hmda.txt", None])
def test_dataset_file_must_be_a_csv_inside_data_raw_hmda(name):
    assert any(e.startswith("dataset_file:") for e in errors_for(dataset_file=name))


def test_unreadable_config_file_raises_config_error(tmp_path):
    with pytest.raises(ConfigError, match="cannot read"):
        config.load_model_config(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("model: [unclosed\n")
    with pytest.raises(ConfigError):
        config.load_model_config(bad)
