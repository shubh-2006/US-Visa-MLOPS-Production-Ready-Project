"""Nested development study with separate search, calibration and threshold roles."""

from dataclasses import dataclass
from time import perf_counter
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score
from threadpoolctl import threadpool_limits

from us_visa.components.data_transformation import FEATURES
from us_visa.components.model_trainer import denied_probability, FROZEN_CONFIG, make_candidate
from us_visa.experiments.benchmark import Recipe, build_estimator, metric_values, _fold_hash, _stats

OUTER_SEED = 31415
OUTER_FOLDS = 3
INNER_FOLDS = 3
METHODS = ("none", "sigmoid", "isotonic")
THRESHOLDS = np.round(np.arange(.05, .951, .025), 3)


@dataclass(frozen=True)
class Candidate:
    name: str
    params: dict


# Small, explicit regularization search. Each family includes its repeated-CV
# baseline. No grid is chosen by inspecting the outer scoring folds.
RF_CANDIDATES = (
    Candidate("rf_baseline", {"n_estimators": 100, "max_depth": 14, "min_samples_leaf": 5, "class_weight": None}),
    Candidate("rf_shallow", {"n_estimators": 200, "max_depth": 8, "min_samples_leaf": 10, "class_weight": None}),
    Candidate("rf_regularized", {"n_estimators": 200, "max_depth": 12, "min_samples_leaf": 10, "class_weight": None}),
    Candidate("rf_deeper", {"n_estimators": 200, "max_depth": 18, "min_samples_leaf": 3, "class_weight": None}),
    Candidate("rf_weighted", {"n_estimators": 100, "max_depth": 14, "min_samples_leaf": 5, "class_weight": "balanced_subsample"}),
)
CAT_CANDIDATES = (
    Candidate("cat_baseline", {"iterations": 350, "depth": 5, "learning_rate": .05, "l2_leaf_reg": 5}),
    Candidate("cat_shallow", {"iterations": 350, "depth": 4, "learning_rate": .05, "l2_leaf_reg": 5}),
    Candidate("cat_regularized", {"iterations": 350, "depth": 5, "learning_rate": .05, "l2_leaf_reg": 12}),
    Candidate("cat_deeper", {"iterations": 300, "depth": 6, "learning_rate": .05, "l2_leaf_reg": 8}),
    Candidate("cat_weighted", {"iterations": 350, "depth": 5, "learning_rate": .05, "l2_leaf_reg": 5, "auto_class_weights": "Balanced"}),
)
LOGISTIC_CANDIDATES = (Candidate("logistic_baseline", {"C": 1.0, "class_weight": None}),)


def role_split(outer_fit, y, seed):
    """Use disjoint 80/10/10 model-development/calibration/selection roles."""
    development, reserve = train_test_split(
        outer_fit, test_size=.2, random_state=seed, stratify=y[outer_fit],
    )
    calibration, selection = train_test_split(
        reserve, test_size=.5, random_state=seed + 1, stratify=y[reserve],
    )
    return development, calibration, selection


def _log_odds(probabilities):
    p = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


class ProbabilityCalibrator:
    """Logistic recalibration of log-odds or monotonic isotonic regression."""

    def __init__(self, method):
        if method not in METHODS:
            raise ValueError(f"Unknown calibration method: {method}")
        self.method = method
        self.model = None

    def fit(self, probabilities, y):
        if self.method == "sigmoid":
            self.model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
            self.model.fit(_log_odds(probabilities), y)
        elif self.method == "isotonic":
            self.model = IsotonicRegression(out_of_bounds="clip", y_min=0., y_max=1.)
            self.model.fit(probabilities, y)
        return self

    def predict(self, probabilities):
        if self.method == "none":
            return np.asarray(probabilities, dtype=float)
        if self.model is None:
            raise RuntimeError("Calibrator not fitted.")
        if self.method == "sigmoid":
            return self.model.predict_proba(_log_odds(probabilities))[:, 1]
        return self.model.predict(probabilities)


def choose_threshold(y, probabilities):
    """Maximize selection-set macro F1; ties favor the threshold nearest 0.5."""
    scores = [float(f1_score(y, probabilities >= t, average="macro", labels=[0, 1], zero_division=0)) for t in THRESHOLDS]
    i = max(range(len(scores)), key=lambda i: (scores[i], -abs(THRESHOLDS[i] - .5), -THRESHOLDS[i]))
    return float(THRESHOLDS[i]), scores[i]


def _candidate_model(family, candidate, seed, jobs):
    if family == "catboost":
        recipe = Recipe("cat", "catboost", "native")
    else:
        recipe = Recipe(family, family)
    model = build_estimator(recipe, seed, jobs)
    model.named_steps["model"].set_params(**candidate.params)
    return model


def _search(X, y, development, inner_splits, family, candidates, seed, jobs, progress, outer_fold):
    rows = []
    for candidate in candidates:
        metrics, times = [], []
        for inner_fold, (fit, score) in enumerate(inner_splits, 1):
            model = _candidate_model(family, candidate, seed, jobs)
            start = perf_counter()
            model.fit(X.iloc[development[fit]], y[development[fit]])
            times.append(perf_counter() - start)
            p = denied_probability(model, X.iloc[development[score]])
            ap = float(average_precision_score(y[development[score]], p))
            metrics.append(ap)
            progress(f"outer={outer_fold} {family} {candidate.name} inner={inner_fold}: AP={ap:.4f} ({times[-1]:.1f}s)")
        rows.append({
            "candidate": candidate.name, "params": candidate.params,
            "fold_average_precision": metrics, "average_precision": _stats(metrics),
            "fit_seconds": times,
        })
    # Stable ordering breaks exact ties by the predeclared candidate order.
    best_index = max(range(len(rows)), key=lambda i: rows[i]["average_precision"]["mean"])
    return candidates[best_index], rows


def _fit_and_calibrate(X, y, development, calibration, selection, outer_score,
                       family, candidate, seed, jobs):
    model = _candidate_model(family, candidate, seed, jobs)
    start = perf_counter()
    model.fit(X.iloc[development], y[development])
    fit_seconds = perf_counter() - start
    p_cal = denied_probability(model, X.iloc[calibration])
    p_sel = denied_probability(model, X.iloc[selection])
    methods = []
    fitted = {}
    for method in METHODS:
        calibrator = ProbabilityCalibrator(method).fit(p_cal, y[calibration])
        fitted[method] = calibrator
        calibrated = calibrator.predict(p_sel)
        threshold, selection_f1 = choose_threshold(y[selection], calibrated)
        methods.append({
            "method": method, "selection_brier": float(brier_score_loss(y[selection], calibrated)),
            "selection_macro_f1": selection_f1, "threshold": threshold,
        })
    # Lock both the method and operating threshold before reading outer labels.
    selected = min(methods, key=lambda row: row["selection_brier"])
    start = perf_counter()
    p_outer = denied_probability(model, X.iloc[outer_score])
    predict_seconds = perf_counter() - start
    for row in methods:
        calibrator = fitted[row["method"]]
        scores = calibrator.predict(p_outer)
        row["outer_metrics_at_fixed_05"] = metric_values(y[outer_score], scores, .5)
        row["outer_metrics_at_selected_threshold"] = metric_values(y[outer_score], scores, row["threshold"])
    return {
        "selected_candidate": candidate.name, "selected_params": candidate.params,
        "selected_calibration": selected["method"], "selected_threshold": selected["threshold"],
        "outer_metrics": selected["outer_metrics_at_selected_threshold"],
        "calibration_comparison": methods, "fit_seconds": fit_seconds,
        "raw_batch_predict_seconds": predict_seconds,
    }


def run_nested_study(X, y, families, outer_seed=OUTER_SEED, outer_folds=OUTER_FOLDS,
                     inner_folds=INNER_FOLDS, jobs=2, progress=print):
    if list(X.columns) != FEATURES or len(X) != len(y) or set(np.unique(y)) != {0, 1}:
        raise ValueError("Expected the frozen model feature contract and binary labels.")
    if outer_folds < 2 or inner_folds < 2 or jobs < 1 or not families:
        raise ValueError("Invalid study configuration.")
    y = np.asarray(y, dtype=int)
    output = {family: [] for family in families}
    reference = []
    plans = []
    with threadpool_limits(limits=jobs):
        for fold, (outer_fit, outer_score) in enumerate(
            StratifiedKFold(n_splits=outer_folds, shuffle=True, random_state=outer_seed).split(X, y), 1
        ):
            seed = outer_seed + fold * 100
            development, calibration, selection = role_split(outer_fit, y, seed)
            inner_splits = list(StratifiedKFold(
                n_splits=inner_folds, shuffle=True, random_state=seed + 2,
            ).split(X.iloc[development], y[development]))
            plans.append({
                "fold": fold, "seed": seed,
                "roles": {
                    name: {"n": len(indices), "denied_n": int(y[indices].sum()), "index_sha256": _fold_hash(indices)}
                    for name, indices in (("development", development), ("calibration", calibration),
                                          ("selection", selection), ("outer_score", outer_score))
                },
                "inner_folds": [
                    {"fold": i, "fit_index_sha256": _fold_hash(development[fit]),
                     "score_index_sha256": _fold_hash(development[score])}
                    for i, (fit, score) in enumerate(inner_splits, 1)
                ],
            })
            progress(f"Outer fold {fold}: development={len(development)}, calibration={len(calibration)}, selection={len(selection)}, score={len(outer_score)}")
            for family, candidates in families.items():
                if not candidates:
                    raise ValueError(f"No candidates for {family}")
                if family == "logistic":
                    candidate, search = candidates[0], []
                else:
                    candidate, search = _search(X, y, development, inner_splits, family, candidates, seed, jobs, progress, fold)
                result = _fit_and_calibrate(
                    X, y, development, calibration, selection, outer_score,
                    family, candidate, seed, jobs,
                )
                result.update(fold=fold, search=search)
                output[family].append(result)
                progress(f"LOCKED {family}: {candidate.name}, {result['selected_calibration']}, threshold={result['selected_threshold']:.3f} | outer AP={result['outer_metrics']['average_precision']:.4f}, macro F1={result['outer_metrics']['macro_f1']:.4f}")
            # Separate reference: the registered recipe uses all outer-fit rows
            # and its existing 0.40 threshold, not the three-role design.
            model = make_candidate(FROZEN_CONFIG)
            start = perf_counter()
            model.fit(X.iloc[outer_fit], y[outer_fit])
            fit_seconds = perf_counter() - start
            p = denied_probability(model, X.iloc[outer_score])
            reference.append({
                "fold": fold, "fit_n": len(outer_fit), "fit_seconds": fit_seconds,
                "outer_metrics": metric_values(y[outer_score], p, FROZEN_CONFIG["threshold"]),
            })
    summaries = {}
    for family, rows in {**output, "frozen_reference": reference}.items():
        summaries[family] = {
            key: _stats([row["outer_metrics"][key] for row in rows]) for key in rows[0]["outer_metrics"]
        }
    deltas = {
        family: {
            key: _stats([a["outer_metrics"][key] - b["outer_metrics"][key] for a, b in zip(rows, reference)])
            for key in ("average_precision", "macro_f1", "brier")
        } for family, rows in output.items()
    }
    return {
        "outer_seed": outer_seed, "outer_folds": outer_folds, "inner_folds": inner_folds,
        "training_rows": len(y), "fold_plan": plans, "families": output, "frozen_reference": reference,
        "summary": summaries, "paired_deltas_vs_reference": deltas,
    }
