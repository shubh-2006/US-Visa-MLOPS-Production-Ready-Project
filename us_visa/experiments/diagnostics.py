"""Aggregate diagnostics for a verified, frozen historical model; never refit or promote."""

from math import sqrt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, confusion_matrix, f1_score, log_loss, recall_score, roc_auc_score,
    roc_curve, precision_recall_curve,
)

from us_visa.components.data_transformation import FEATURES, TARGET_MAP
from us_visa.components.model_trainer import denied_probability
from us_visa.utils.dataset_contract import DEFAULT_MANIFEST, read_json, read_schema, split_from_manifest

SEED = 20261227
MIN_SUPPORT = 20


def load_partitions(csv_path, manifest_path=DEFAULT_MANIFEST):
    data = pd.read_csv(csv_path)
    partitions, fingerprint = split_from_manifest(data, read_schema(), read_json(manifest_path))
    return partitions, fingerprint


def metrics(y, scores, threshold, weights=None):
    y = np.asarray(y)
    predictions = (scores >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y, predictions, sample_weight=weights)),
        "macro_f1": float(f1_score(y, predictions, average="macro", labels=[0, 1], zero_division=0, sample_weight=weights)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predictions, sample_weight=weights)),
        "denied_recall": float(recall_score(y, predictions, zero_division=0, sample_weight=weights)),
        "roc_auc": float(roc_auc_score(y, scores, sample_weight=weights)),
        "average_precision": float(average_precision_score(y, scores, sample_weight=weights)),
        "brier": float(brier_score_loss(y, scores, sample_weight=weights)),
        "log_loss": float(log_loss(y, scores, labels=[0, 1], sample_weight=weights)),
    }


def labels(frame):
    return frame["case_status"].map(TARGET_MAP).to_numpy(dtype=int)


def verify_evaluation(y, scores, threshold, stored):
    """Require diagnostics to reproduce the integrity-verified evaluation first."""
    if len(y) != stored["n"]:
        raise ValueError("Partition size differs from the registered benchmark.")
    actual = metrics(y, scores, threshold)
    for key, expected in stored["metrics"].items():
        name = "average_precision" if key == "pr_auc" else key
        if name not in actual or not np.isclose(actual[name], expected, rtol=0, atol=1e-8):
            raise ValueError(f"Frozen evaluation mismatch: {key}")
    if confusion_matrix(y, scores >= threshold, labels=[0, 1]).tolist() != stored["confusion_matrix"]:
        raise ValueError("Frozen confusion matrix mismatch.")
    return actual


def bootstrap_intervals(y, scores, threshold, repetitions=1000, seed=SEED):
    """IID paired row bootstrap, conditional on the fitted model, without refitting."""
    rng = np.random.default_rng(seed)
    y, scores = np.asarray(y), np.asarray(scores)
    if repetitions < 2 or set(np.unique(y)) != {0, 1}:
        raise ValueError("Bootstrap requires both classes and at least two replicates.")
    estimates = metrics(y, scores, threshold)
    samples = {name: [] for name in estimates}
    for _ in range(repetitions):
        indices = rng.integers(0, len(y), size=len(y))
        actual = y[indices]
        if len(np.unique(actual)) < 2:
            continue
        for name, value in metrics(actual, scores[indices], threshold).items():
            samples[name].append(value)
    valid = len(samples["macro_f1"])
    if valid < max(2, int(.95 * repetitions)):
        raise ValueError("Too many degenerate bootstrap replicates.")
    return {
        "method": "paired IID row bootstrap, percentile 95%, fixed fitted model",
        "requested_replicates": repetitions, "valid_replicates": valid, "seed": seed,
        "metrics": {
            name: {"estimate": estimate, "lower": float(np.quantile(samples[name], .025)),
                   "upper": float(np.quantile(samples[name], .975))}
            for name, estimate in estimates.items()
        },
    }


def wilson_interval(successes, total):
    if total < 1:
        return None
    z = 1.959963984540054
    p = successes / total
    denominator = 1 + z*z / total
    center = (p + z*z/(2*total)) / denominator
    half = z * sqrt(p*(1-p)/total + z*z/(4*total*total)) / denominator
    return {"estimate": p, "lower": max(0., center-half), "upper": min(1., center+half),
            "numerator": int(successes), "denominator": int(total)}


def subgroup_uncertainty(frame, scores, threshold, minimum_support=MIN_SUPPORT):
    y = labels(frame)
    predictions = scores >= threshold
    groups = frame["continent"].to_numpy()
    rows = []
    for group in pd.unique(groups):
        mask = groups == group
        tn, fp, fn, tp = map(int, confusion_matrix(y[mask], predictions[mask], labels=[0, 1]).ravel())
        certified, denied = tn+fp, fn+tp
        rows.append({
            "continent": str(group), "n": int(mask.sum()), "certified_n": certified, "denied_n": denied,
            "denied_recall": wilson_interval(tp, denied) if denied >= minimum_support else None,
            "false_denied_rate": wilson_interval(fp, certified) if certified >= minimum_support else None,
        })
    return sorted(rows, key=lambda row: (-row["n"], row["continent"]))


def calibration_summary(y, scores, bins=10):
    y, scores = np.asarray(y), np.asarray(scores)
    if bins < 2:
        raise ValueError("At least two bins required.")
    # Fixed equal-width bins; probability 1 belongs to the final bin.
    index = np.minimum((scores*bins).astype(int), bins-1)
    rows, error = [], 0.
    for i in range(bins):
        selected = index == i
        n = int(selected.sum())
        row = {"left": i/bins, "right": (i+1)/bins, "n": n,
               "mean_score": None, "observed_denied": None}
        if n:
            mean = float(scores[selected].mean())
            observed = wilson_interval(int(y[selected].sum()), n)
            row.update(mean_score=mean, observed_denied=observed)
            error += n/len(y)*abs(mean-observed["estimate"])
        rows.append(row)
    return {"bins": rows, "ece": error, "binning": "equal-width", "n": len(y)}


def _curve_points(x, y, max_points=201):
    indices = np.unique(np.linspace(0, len(x)-1, min(len(x), max_points)).round().astype(int))
    return [{"x": float(x[i]), "y": float(y[i])} for i in indices]


def discrimination_curves(y, scores):
    fpr, tpr, _ = roc_curve(y, scores)
    precision, recall, _ = precision_recall_curve(y, scores)
    return {
        "roc": _curve_points(fpr, tpr),
        "precision_recall": _curve_points(recall[::-1], precision[::-1]),
        "roc_auc": float(roc_auc_score(y, scores)),
        "average_precision": float(average_precision_score(y, scores)),
        "denied_prevalence": float(np.mean(y)),
        "plot_note": "Curve points downsampled for display; scalar scores computed on all predictions.",
    }


def threshold_diagnostics(y, scores, locked_threshold):
    """Validation-only sensitivity; no alternative threshold is selected."""
    values = sorted(set(np.round(np.linspace(.05, .95, 37), 3).tolist() + [float(locked_threshold)]))
    rows = []
    for threshold in values:
        pred = scores >= threshold
        rows.append({
            "threshold": threshold, "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
            "denied_recall": float(recall_score(y, pred, zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "accuracy": float(accuracy_score(y, pred)),
        })
    return {"locked_threshold": locked_threshold, "points": rows, "selection": "none; descriptive sensitivity only"}


def permutation_diagnostics(model, frame, y, baseline_scores, threshold, repeats=8, seed=SEED, progress=print):
    """Validation-only raw-feature perturbations applied to the complete pipeline."""
    if repeats < 2:
        raise ValueError("At least two permutations required.")
    X = frame[FEATURES].reset_index(drop=True)
    baseline = metrics(y, baseline_scores, threshold)
    rng = np.random.default_rng(seed)
    definitions = [(name, [name], False) for name in FEATURES if name not in ("prevailing_wage", "unit_of_wage")]
    definitions += [
        ("wage_amount_within_unit", ["prevailing_wage"], True),
        ("wage_amount_and_unit", ["prevailing_wage", "unit_of_wage"], False),
    ]
    results = []
    for name, columns, within_unit in definitions:
        deltas = {"average_precision_drop": [], "macro_f1_drop": [], "brier_increase": []}
        for _ in range(repeats):
            changed = X.copy()
            order = rng.permutation(len(X))
            if within_unit:
                order = np.arange(len(X))
                for positions in X.groupby("unit_of_wage", sort=True).indices.values():
                    order[positions] = rng.permutation(positions)
            for column in columns:
                changed[column] = X[column].to_numpy()[order]
            m = metrics(y, denied_probability(model, changed), threshold)
            deltas["average_precision_drop"].append(baseline["average_precision"]-m["average_precision"])
            deltas["macro_f1_drop"].append(baseline["macro_f1"]-m["macro_f1"])
            deltas["brier_increase"].append(m["brier"]-baseline["brier"])
        result = {"feature": name, "columns": columns, "within_wage_unit": within_unit,
                  "deltas": {key: {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)),
                                   "repeats": [float(v) for v in values]} for key, values in deltas.items()}}
        results.append(result)
        progress(f"  {name}: AP drop={result['deltas']['average_precision_drop']['mean']:+.4f}")
    return {"seed": seed, "repeats": repeats,
            "features": sorted(results, key=lambda r: -r["deltas"]["average_precision_drop"]["mean"]),
            "note": "Aggregate dependence, not causal effects. Wage amount is permuted within unit, or amount and unit jointly. Correlated features can share importance."}


def distribution_stress(frame, y, scores, threshold):
    """Reweight observed validation rows; do not fabricate new labels or refit."""
    scenarios = [
        ("observed_validation", np.ones(len(y)), "Observed validation composition"),
        ("hourly_wage_upweighted", np.where(frame["unit_of_wage"].to_numpy() == "Hour", 3., 1.), "Hourly wage records receive 3× weight"),
        ("high_school_upweighted", np.where(frame["education_of_employee"].to_numpy() == "High School", 2., 1.), "High-school education records receive 2× weight"),
    ]
    prevalence = float(np.mean(y))
    for target in (.20, .45):
        weights = np.where(y == 1, target/prevalence, (1-target)/(1-prevalence))
        scenarios.append((f"denied_prevalence_{int(target*100)}", weights, f"Historical denied prevalence reweighted to {target:.0%}"))
    results = []
    for name, weights, description in scenarios:
        results.append({
            "scenario": name, "description": description,
            "weighted_denied_prevalence": float(np.average(y, weights=weights)),
            "effective_sample_size": float(weights.sum()**2 / np.square(weights).sum()),
            "metrics": metrics(y, scores, threshold, weights=weights),
        })
    return {"scenarios": results, "note": "Sensitivity to reweighting observed historical rows. No new population, temporal data, or causal effect is established."}


def run_diagnostics(service, partitions, fingerprint, bootstrap=1000, permutations=8, progress=print):
    if service.metadata["dataset_sha256"] != fingerprint:
        raise ValueError("Dataset snapshot does not match the pinned model.")
    threshold = service.threshold
    scored = {}
    prevalence = float(labels(partitions["train"]).mean())
    report = {"model_version": service.version, "model_sha256": service.metadata["model_sha256"],
              "dataset_sha256": fingerprint, "threshold": threshold, "training_denied_prevalence": prevalence}
    for offset, (name, split) in enumerate((("validation", "validation"), ("holdout", "test"))):
        frame = partitions[split]
        y = labels(frame)
        scores = denied_probability(service.model, frame[FEATURES])
        base = verify_evaluation(y, scores, threshold, service.evaluation[name])
        progress(f"{name}: registered metrics and confusion matrix verified")
        scored[name] = (frame, y, scores)
        report[name] = {
            "n": len(y), "metrics": base,
            "confidence_intervals": bootstrap_intervals(y, scores, threshold, bootstrap, SEED+offset),
            "calibration": calibration_summary(y, scores),
            "discrimination": discrimination_curves(y, scores),
            "constant_prevalence_brier": float(brier_score_loss(y, np.full(len(y), prevalence))),
            "subgroup_uncertainty": subgroup_uncertainty(frame, scores, threshold),
        }
    frame, y, scores = scored["validation"]
    progress("Validation-only feature permutation diagnostics")
    report["permutation_importance"] = permutation_diagnostics(
        service.model, frame, y, scores, threshold, permutations, progress=progress)
    report["threshold_diagnostics"] = threshold_diagnostics(y, scores, threshold)
    report["distribution_stress"] = distribution_stress(frame, y, scores, threshold)
    return report
