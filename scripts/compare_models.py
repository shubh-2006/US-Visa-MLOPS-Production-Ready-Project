"""Repeat paired training-fold model comparisons without touching serving artifacts."""

import argparse
from datetime import datetime
from pathlib import Path
import uuid

from us_visa.experiments.benchmark import (
    CORE, BOOSTING, SEEDS, FOLDS, PRIMARY_METRIC,
    load_training, run_benchmark, runtime_versions,
)
from us_visa.utils.dataset_contract import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default="notebook/EasyVisa.csv")
    parser.add_argument("--profile", choices=("full", "core"), default="full",
                        help="Full includes XGBoost and native CatBoost; core uses scikit-learn only.")
    parser.add_argument("--quick", action="store_true", help="One seed for a diagnostic run, not the final comparison.")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    full = args.profile == "full"
    versions = runtime_versions(full)
    X, y, fingerprint = load_training(args.csv)
    seeds = SEEDS[:1] if args.quick else SEEDS
    recipes = CORE + BOOSTING if full else CORE
    output = Path("artifact/model_comparison") / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8])
    print(f"Source fingerprint: {fingerprint}")
    print(f"Training records: {len(y):,}; denied prevalence: {y.mean():.4f}")
    print(f"Recipes: {len(recipes)}; seeds: {seeds}; folds: {FOLDS}; fit tasks: {len(recipes) * len(seeds) * FOLDS}")
    print("Validation and holdout excluded from fitting and scoring.")
    report = run_benchmark(X, y, recipes, seeds=seeds, folds=FOLDS, jobs=args.jobs, progress=lambda msg: print(msg, flush=True))
    report.update({
        "report_version": 1, "experiment_id": "easyvisa-repeated-cv-v1",
        "dataset_sha256": fingerprint, "versions": versions, "jobs": args.jobs,
        "profile": args.profile, "quick": args.quick, "partition": "train",
        "selection": "exploratory comparison; no automatic promotion or model export",
        "interpretation": [
            "Mean fold average precision for Denied is the primary threshold-independent ranking metric.",
            "Macro F1 and recall use each recipe's fixed threshold; raw scores are not calibrated probabilities.",
            "The reference uses the previously selected 0.40 threshold; other recipes use 0.50. Threshold metrics are descriptive, not a fair threshold-optimized ranking.",
            "Fold standard deviations are descriptive, not independent-sample confidence intervals.",
            "The source is fingerprint-verified; validation and historical holdout are not scored.",
            "The reference recipe preserves the registered calibrated model's settings, not its fitted weights.",
        ],
    })
    path = output / "comparison_report.json"
    write_json(path, report)
    print("\nModel comparison (mean ± SD across paired outer folds)")
    print(f"{'Recipe':30s} {'AP':>8s} {'AP SD':>8s} {'ROC-AUC':>8s} {'Macro F1':>9s} {'Brier':>8s}")
    for row in report["models"]:
        metrics = row["summary"]
        print(f"{row['recipe']['name']:30s} {metrics[PRIMARY_METRIC]['mean']:8.4f} "
              f"{metrics[PRIMARY_METRIC]['std']:8.4f} {metrics['roc_auc']['mean']:8.4f} "
              f"{metrics['macro_f1']['mean']:9.4f} {metrics['brier']['mean']:8.4f}")
    print("\nPaired AP changes (variant minus base):")
    for contrast in report["ablation_contrasts"]:
        print(f"  {contrast['base']} -> {contrast['variant']}: {contrast['average_precision_delta']['mean']:+.4f}")
    print(f"Report: {path}")
    print("Model registry unchanged.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
