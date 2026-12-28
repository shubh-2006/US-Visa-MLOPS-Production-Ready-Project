"""Paired, repeated cross-validation on the frozen development training partition."""

from dataclasses import asdict, dataclass
from importlib.metadata import version
import hashlib
import platform
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, f1_score, log_loss, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import threadpool_limits

from us_visa.components.data_transformation import (
    FEATURES, NUMERIC_FEATURES, CATEGORICAL_FEATURES, TARGET_MAP, clean_features,
)
from us_visa.components.model_trainer import FROZEN_CONFIG, denied_probability, make_candidate
from us_visa.utils.dataset_contract import (
    DEFAULT_MANIFEST, read_json, read_schema, verify_manifest,
)

SEEDS = (42, 101, 202)
FOLDS = 3
PRIMARY_METRIC = "average_precision"
PERCENTILE = "wage_unit_percentile"


@dataclass(frozen=True)
class Recipe:
    name: str
    family: str
    representation: str = "raw"
    balanced: bool = False
    threshold: float = 0.5


CORE = (
    Recipe("majority", "dummy"),
    Recipe("logistic", "logistic"),
    Recipe("logistic_balanced", "logistic", balanced=True),
    Recipe("logistic_balanced_log", "logistic", "log", True),
    Recipe("logistic_balanced_rank", "logistic", "rank", True),
    Recipe("rf", "rf"),
    Recipe("rf_balanced", "rf", balanced=True),
    Recipe("rf_balanced_rank", "rf", "rank", True),
    Recipe("hist_gradient_boosting", "hist"),
    Recipe("rf_sigmoid_reference", "reference", balanced=True, threshold=0.4),
)
BOOSTING = (
    Recipe("xgboost", "xgboost"),
    Recipe("catboost_native", "catboost", "native"),
)


class FeatureRepresentation(BaseEstimator, TransformerMixin):
    """Deterministic log features or a train-only empirical wage-unit percentile.

    A midrank CDF handles ties. An unseen unit falls back to the fitted global
    wage distribution; the official schema restricts units to four known values.
    No wage annualization or applicant-level extrapolation is implied.
    """

    def __init__(self, mode="raw"):
        self.mode = mode

    def fit(self, X, y=None):
        if self.mode not in ("raw", "log", "rank"):
            raise ValueError(f"Unknown feature representation: {self.mode}")
        self.fitted_ = True
        if self.mode == "rank":
            self.unit_wages_ = {
                unit: np.sort(group["prevailing_wage"].to_numpy(dtype=float))
                for unit, group in X.groupby("unit_of_wage")
            }
            self.global_wages_ = np.sort(X["prevailing_wage"].to_numpy(dtype=float))
        return self

    def transform(self, X):
        check_is_fitted(self, "fitted_")
        result = X.copy()
        if self.mode == "log":
            for name in ("no_of_employees", "prevailing_wage"):
                result[name] = np.log1p(result[name])
        elif self.mode == "rank":
            ranks = np.empty(len(result), dtype=float)
            units = result["unit_of_wage"].to_numpy()
            wages = result["prevailing_wage"].to_numpy(dtype=float)
            for unit in pd.unique(units):
                mask = units == unit
                reference = self.unit_wages_.get(unit, self.global_wages_)
                left = np.searchsorted(reference, wages[mask], side="left")
                right = np.searchsorted(reference, wages[mask], side="right")
                ranks[mask] = (left + right) / (2.0 * len(reference))
            result[PERCENTILE] = ranks
        return result


def build_estimator(recipe, seed, jobs):
    """Build an independent estimator for each outer training fold."""
    if recipe.family == "reference":
        # Keep the exact production recipe, including its original internal seed.
        return make_candidate(FROZEN_CONFIG)
    if recipe.family == "dummy":
        classifier = DummyClassifier(strategy="most_frequent")
    elif recipe.family == "logistic":
        classifier = LogisticRegression(
            C=1.0, max_iter=2000, solver="lbfgs",
            class_weight="balanced" if recipe.balanced else None, random_state=seed,
        )
    elif recipe.family == "rf":
        parameters = dict(FROZEN_CONFIG["model"])
        parameters.update(n_jobs=jobs, class_weight="balanced_subsample" if recipe.balanced else None)
        classifier = RandomForestClassifier(random_state=seed, **parameters)
    elif recipe.family == "hist":
        classifier = HistGradientBoostingClassifier(
            max_iter=150, max_leaf_nodes=31, learning_rate=0.08,
            l2_regularization=1.0, random_state=seed, early_stopping=False,
        )
    elif recipe.family == "xgboost":
        from xgboost import XGBClassifier
        classifier = XGBClassifier(
            n_estimators=250, max_depth=4, learning_rate=0.05, min_child_weight=5,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
            objective="binary:logistic", eval_metric="logloss",
            tree_method="hist", random_state=seed, n_jobs=jobs,
        )
    elif recipe.family == "catboost":
        from catboost import CatBoostClassifier
        classifier = CatBoostClassifier(
            iterations=350, depth=5, learning_rate=0.05, l2_leaf_reg=5,
            loss_function="Logloss", random_seed=seed, thread_count=jobs,
            cat_features=CATEGORICAL_FEATURES, verbose=False, allow_writing_files=False,
        )
        # Native category processing is part of the CatBoost training recipe.
        return Pipeline([
            ("clean", FunctionTransformer(clean_features, validate=False)),
            ("model", classifier),
        ])
    else:
        raise ValueError(f"Unknown model family: {recipe.family}")
    numeric = NUMERIC_FEATURES + ([PERCENTILE] if recipe.representation == "rank" else [])
    preprocessing = ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numeric),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), CATEGORICAL_FEATURES),
    ])
    return Pipeline([
        ("clean", FunctionTransformer(clean_features, validate=False)),
        ("representation", FeatureRepresentation(recipe.representation)),
        ("preprocess", preprocessing),
        ("model", classifier),
    ])


def load_training(csv_path, manifest_path=DEFAULT_MANIFEST):
    """Verify the complete source snapshot, then expose only frozen training rows."""
    frame = pd.read_csv(csv_path)
    manifest = read_json(manifest_path)
    fingerprint = verify_manifest(frame, read_schema(), manifest)
    train = frame.set_index("case_id").loc[manifest["splits"]["train"]]
    return (
        train[FEATURES].reset_index(drop=True),
        train["case_status"].map(TARGET_MAP).to_numpy(dtype=int),
        fingerprint,
    )


def metric_values(y, probabilities, threshold):
    labels = (probabilities >= threshold).astype(int)
    return {
        "average_precision": float(average_precision_score(y, probabilities)),
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "macro_f1": float(f1_score(y, labels, average="macro", labels=[0, 1], zero_division=0)),
        "accuracy": float(accuracy_score(y, labels)),
        "balanced_accuracy": float(balanced_accuracy_score(y, labels)),
        "denied_recall": float(recall_score(y, labels, zero_division=0)),
        "brier": float(brier_score_loss(y, probabilities)),
        "log_loss": float(log_loss(y, probabilities, labels=[0, 1])),
    }


def _stats(values):
    values = np.asarray(values, dtype=float)
    return {"mean": float(values.mean()), "std": float(values.std(ddof=1)) if len(values) > 1 else None}


def _fold_hash(indices):
    return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


def _jsonable(value):
    """Estimator parameters may contain NaN or numpy scalars."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def run_benchmark(X, y, recipes, seeds=SEEDS, folds=FOLDS, jobs=2, progress=print):
    """Fit on identical outer folds, collect aggregate OOF results, never export estimators."""
    y = np.asarray(y, dtype=int)
    if list(X.columns) != FEATURES or set(np.unique(y)) != {0, 1} or len(X) != len(y):
        raise ValueError("Expected the exact feature contract and binary labels.")
    if len(seeds) != len(set(seeds)) or not seeds or folds < 2 or jobs < 1:
        raise ValueError("Invalid repeated CV configuration.")
    if not recipes or len({r.name for r in recipes}) != len(recipes):
        raise ValueError("Expected uniquely named model recipes.")
    fold_plan = []
    results = {r.name: {"recipe": asdict(r), "folds": [], "repeats": []} for r in recipes}
    with threadpool_limits(limits=jobs):
        for seed in seeds:
            splits = list(StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed).split(X, y))
            fold_plan.extend({
                "seed": seed, "fold": i, "fit_n": len(fit), "score_n": len(score),
                "fit_index_sha256": _fold_hash(fit), "score_index_sha256": _fold_hash(score),
            } for i, (fit, score) in enumerate(splits, 1))
            for recipe in recipes:
                oof = np.full(len(y), np.nan)
                for i, (fit, score) in enumerate(splits, 1):
                    model = build_estimator(recipe, seed, jobs)
                    entry = results[recipe.name]
                    if "estimator_parameters_by_seed" not in entry:
                        entry["estimator_parameters_by_seed"] = {}
                    if str(seed) not in entry["estimator_parameters_by_seed"]:
                        if recipe.family == "reference":
                            params = FROZEN_CONFIG
                        else:
                            params = model.named_steps["model"].get_params(deep=False)
                        entry["estimator_parameters_by_seed"][str(seed)] = _jsonable(params)
                    start = perf_counter()
                    model.fit(X.iloc[fit], y[fit])
                    fit_seconds = perf_counter() - start
                    start = perf_counter()
                    probabilities = denied_probability(model, X.iloc[score])
                    predict_seconds = perf_counter() - start
                    if np.isfinite(oof[score]).any():
                        raise RuntimeError("Duplicate out-of-fold predictions.")
                    oof[score] = probabilities
                    metrics = metric_values(y[score], probabilities, recipe.threshold)
                    results[recipe.name]["folds"].append({
                        "seed": seed, "fold": i, "metrics": metrics,
                        "fit_seconds": fit_seconds, "predict_seconds": predict_seconds,
                    })
                    progress(f"seed={seed} fold={i}/{folds} {recipe.name}: AP={metrics[PRIMARY_METRIC]:.4f} ({fit_seconds:.1f}s)")
                if not np.isfinite(oof).all():
                    raise RuntimeError("Missing out-of-fold predictions.")
                results[recipe.name]["repeats"].append({
                    "seed": seed, "metrics": metric_values(y, oof, recipe.threshold),
                })
    # The primary ranking statistic is mean fold AP, avoiding pooled-score
    # scale mismatches across different fitted folds. OOF pooled metrics are
    # reported separately as diagnostics for each repeat.
    for entry in results.values():
        entry["summary"] = {
            key: _stats([row["metrics"][key] for row in entry["folds"]])
            for key in entry["folds"][0]["metrics"]
        }
        entry["mean_fit_seconds"] = float(np.mean([r["fit_seconds"] for r in entry["folds"]]))
    if "rf_balanced" in results:
        baseline = results["rf_balanced"]["folds"]
        for entry in results.values():
            entry["paired_ap_delta_vs_rf_balanced"] = _stats([
                row["metrics"][PRIMARY_METRIC] - ref["metrics"][PRIMARY_METRIC]
                for row, ref in zip(entry["folds"], baseline)
            ])
    # Explicit within-family ablations; comparisons share the same fold rows.
    contrasts = []
    for base, variant in (
        ("logistic", "logistic_balanced"), ("rf", "rf_balanced"),
        ("logistic_balanced", "logistic_balanced_log"),
        ("logistic_balanced", "logistic_balanced_rank"),
        ("rf_balanced", "rf_balanced_rank"),
    ):
        if base in results and variant in results:
            paired = zip(results[base]["folds"], results[variant]["folds"])
            contrasts.append({
                "base": base, "variant": variant,
                "average_precision_delta": _stats([
                    b["metrics"][PRIMARY_METRIC] - a["metrics"][PRIMARY_METRIC] for a, b in paired
                ]),
            })
    return {
        "primary_metric": PRIMARY_METRIC, "seeds": list(seeds), "folds": folds,
        "training_rows": len(y), "denied_prevalence": float(y.mean()),
        "fold_plan": fold_plan, "ablation_contrasts": contrasts,
        "models": sorted(results.values(), key=lambda row: -row["summary"][PRIMARY_METRIC]["mean"]),
    }


def runtime_versions(include_boosting):
    packages = ["scikit-learn", "numpy", "pandas", "scipy", "threadpoolctl"]
    if include_boosting:
        packages += ["xgboost", "catboost"]
    return {"python": platform.python_version(), **{name: version(name) for name in packages}}
