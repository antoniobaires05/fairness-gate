"""Model configuration: which HMDA file, which features, which algorithm and hyperparameters.

ml/model_config.yaml is the one place a new model run is configured; local runs and CI
both read it. load_model_config() validates everything up front and raises one
ConfigError listing every problem, so a bad config fails the build before any training.

The random seed is deliberately NOT configurable (reproducibility): it is ml.models.SEED.

Adding an algorithm = one entry in ALGORITHMS (its hyperparameters, their types and
ranges, and how to build the scikit-learn estimator). Nothing else changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from ml import ingest_hmda

CONFIG_PATH = Path(__file__).resolve().parent / "model_config.yaml"


class ConfigError(ValueError):
    """ml/model_config.yaml is invalid; the message lists every problem."""


@dataclass(frozen=True)
class Param:
    kind: type                       # int or float
    default: Any
    min: float | None = None
    max: float | None = None
    choices: tuple | None = None     # for categorical params like class_weight
    nullable: bool = False           # e.g. max_depth: null = unlimited


@dataclass(frozen=True)
class Algorithm:
    short: str                        # used in report names: vendor_a_<short>
    label: str
    params: dict[str, Param]
    build: Callable[[dict, int], Any]  # (hyperparameters, seed) -> unfitted estimator


CLASS_WEIGHT = Param(str, None, choices=(None, "balanced"))

ALGORITHMS: dict[str, Algorithm] = {
    "logistic_regression": Algorithm(
        short="logreg",
        label="logistic regression",
        params={
            "C": Param(float, 1.0, min=1e-6, max=1e6),  # inverse L2 regularization strength
            "max_iter": Param(int, 2000, min=1, max=100_000),
            "class_weight": CLASS_WEIGHT,
        },
        build=lambda hp, seed: LogisticRegression(**hp, random_state=seed),
    ),
    "random_forest": Algorithm(
        short="rf",
        label="random forest",
        params={
            "n_estimators": Param(int, 300, min=1, max=2000),
            "max_depth": Param(int, None, min=1, max=100, nullable=True),
            "min_samples_leaf": Param(int, 5, min=1, max=1000),
            "class_weight": CLASS_WEIGHT,
        },
        # n_jobs=1: parallel trees sum probabilities in a nondeterministic order, which
        # changes results in the last decimal place between runs (reproducibility).
        build=lambda hp, seed: RandomForestClassifier(**hp, random_state=seed, n_jobs=1),
    ),
}


@dataclass(frozen=True)
class ModelConfig:
    dataset_file: str
    features: tuple[str, ...]          # raw HMDA column names
    algorithm: str
    hyperparameters: dict = field(default_factory=dict)  # complete: defaults filled in

    @property
    def algo(self) -> Algorithm:
        return ALGORITHMS[self.algorithm]

    @property
    def dataset_path(self) -> Path:
        return ingest_hmda.DATA_DIR / self.dataset_file

    def estimator(self, seed: int):
        return self.algo.build(dict(self.hyperparameters), seed)


def _check_param(name: str, value: Any, p: Param) -> str | None:
    where = f"model.hyperparameters.{name}"
    if value is None:
        return None if p.nullable or None in (p.choices or ()) else f"{where}: may not be null"
    if p.choices is not None:
        return None if value in p.choices else f"{where}: must be one of {list(p.choices)}, got {value!r}"
    # bool is an int in Python; never accept True/False as a number.
    ok_types = (int,) if p.kind is int else (int, float)
    if isinstance(value, bool) or not isinstance(value, ok_types):
        return f"{where}: must be {'an integer' if p.kind is int else 'a number'}, got {value!r}"
    if (p.min is not None and value < p.min) or (p.max is not None and value > p.max):
        return f"{where}: must be between {p.min:g} and {p.max:g}, got {value!r}"
    return None


def validate(raw: Any) -> list[str]:
    """Every problem with a parsed config, as human-readable lines (empty = valid)."""
    if not isinstance(raw, dict):
        return ["config must be a mapping with dataset_file, features and model"]
    errors = []

    allowed_keys = {"dataset_file", "features", "model"}
    errors += [f"unknown setting '{k}'" + (" (the seed is fixed at 42 and not configurable)"
                                            if k == "seed" else "")
               for k in raw if k not in allowed_keys]

    name = raw.get("dataset_file")
    if not isinstance(name, str) or not name.endswith(".csv"):
        errors.append("dataset_file: must be a .csv file name in data/raw/hmda/")
    elif Path(name).name != name or name.startswith("."):
        errors.append(f"dataset_file: '{name}' must be a plain file name inside data/raw/hmda/")

    features = raw.get("features")
    if not isinstance(features, list) or not features:
        errors.append("features: must be a non-empty list of HMDA column names")
        features = []
    for col in features:
        verdict = ingest_hmda.blocked_reason(str(col))
        if verdict:
            errors.append(f"features: '{col}' is not allowed -- {verdict[1]}")
        elif col not in ingest_hmda.FEATURE_CATALOG:
            errors.append(f"features: '{col}' is not in the feature catalog "
                          f"(allowed: {', '.join(ingest_hmda.FEATURE_CATALOG)})")
    errors += [f"features: '{c}' is listed more than once"
               for c in sorted({c for c in features if features.count(c) > 1}, key=str)]

    model = raw.get("model")
    if not isinstance(model, dict):
        return errors + ["model: must have an algorithm and hyperparameters"]
    algorithm = model.get("algorithm")
    if algorithm not in ALGORITHMS:
        return errors + [f"model.algorithm: must be one of {list(ALGORITHMS)}, got {algorithm!r}"]
    hp = model.get("hyperparameters") or {}
    if not isinstance(hp, dict):
        return errors + ["model.hyperparameters: must be a mapping"]
    params = ALGORITHMS[algorithm].params
    errors += [f"model.hyperparameters.{k}: not a {algorithm} hyperparameter "
               f"(allowed: {', '.join(params)})" for k in hp if k not in params]
    errors += [e for k, p in params.items() if k in hp and (e := _check_param(k, hp[k], p))]
    return errors


def parse(raw: Any, source: str = "model config") -> ModelConfig:
    errors = validate(raw)
    if errors:
        raise ConfigError(f"{source} is invalid:\n  - " + "\n  - ".join(errors))
    algo = ALGORITHMS[raw["model"]["algorithm"]]
    given = raw["model"].get("hyperparameters") or {}
    return ModelConfig(
        dataset_file=raw["dataset_file"],
        features=tuple(raw["features"]),
        algorithm=raw["model"]["algorithm"],
        hyperparameters={k: given.get(k, p.default) for k, p in algo.params.items()},
    )


def load_model_config(path: str | Path = CONFIG_PATH) -> ModelConfig:
    path = Path(path)
    try:
        raw = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError) as e:
        raise ConfigError(f"{path}: cannot read ({e})") from e
    return parse(raw, str(path))
