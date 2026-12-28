"""Run a training-only nested model selection and calibration study."""

import argparse
from datetime import datetime
import hashlib
from importlib.metadata import version
from pathlib import Path
import uuid

from us_visa.experiments.benchmark import load_training, runtime_versions
from us_visa.experiments.nested_study import RF_CANDIDATES, CAT_CANDIDATES, LOGISTIC_CANDIDATES, run_nested_study
from us_visa.utils.dataset_contract import read_json, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default="notebook/EasyVisa.csv")
    parser.add_argument("--comparison-report", help="Optional Phase 6A report for provenance verification.")
    parser.add_argument("--profile", choices=("full", "rf"), default="full")
    parser.add_argument("--quick", action="store_true", help="One diagnostic configuration per family, two outer/inner folds; not the final study.")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    X, y, fingerprint = load_training(args.csv)
    prior_hash = None
    if args.comparison_report:
        prior = read_json(args.comparison_report)
        if (prior.get("dataset_sha256") != fingerprint or prior.get("partition") != "train"
                or prior.get("experiment_id") != "easyvisa-repeated-cv-v1"
                or prior.get("profile") != "full" or prior.get("quick") is not False):
            parser.error("Expected the completed Phase 6A training-only comparison report for this snapshot.")
        prior_hash = hashlib.sha256(Path(args.comparison_report).read_bytes()).hexdigest()
    full = args.profile == "full"
    versions = runtime_versions(False)
    if full:
        versions["catboost"] = version("catboost")
    families = {"rf": RF_CANDIDATES}
    if full:
        families["catboost"] = CAT_CANDIDATES
    families["logistic"] = LOGISTIC_CANDIDATES
    if args.quick:
        families = {name: candidates[:1] for name, candidates in families.items()}
    folds = 2 if args.quick else 3
    print(f"Dataset fingerprint: {fingerprint}")
    print(f"Training records: {len(y):,}; outer folds: {folds}; inner folds: {folds}")
    print("Each outer training split: 80% model development, 10% calibration, 10% method/threshold selection.")
    print("Hyperparameter search: mean inner AP; calibration selection: Brier; threshold selection: macro F1.")
    print("Original validation and holdout excluded from fitting and scoring.")
    report = run_nested_study(X, y, families, outer_folds=folds, inner_folds=folds, jobs=args.jobs,
                              progress=lambda line: print(line, flush=True))
    report.update({
        "report_version": 1, "experiment_id": "easyvisa-nested-calibration-v1",
        "dataset_sha256": fingerprint, "comparison_report_sha256": prior_hash,
        "versions": versions, "partition": "train", "jobs": args.jobs, "quick": args.quick, "profile": args.profile,
        "selection_protocol": {
            "inner_model_selection": "mean inner fold average precision (Denied)",
            "calibration_selection": "minimum Brier score on selection subset",
            "threshold_selection": "maximum macro F1 on selection subset",
            "outer_scoring": "locked family procedure; no automatic promotion",
            "reference": "frozen recipe trained on all outer training rows, fixed threshold 0.40",
        },
        "limitations": [
            "The outer folds assess each pre-specified family procedure on reused historical training data; they are not an independent external test.",
            "Outer-fold standard deviations are descriptive; outer scores are not used within their respective fold to select parameters.",
            "The frozen reference uses all outer training rows while tuned base estimators use 80%; this is a procedural comparison, not an equal base-training-size ablation.",
            "Other calibration variants are reported as diagnostics; choosing a variant from outer results would require a further evaluation.",
        ],
    })
    output = Path("artifact/nested_study") / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8])
    path = output / "nested_report.json"
    write_json(path, report)
    print("\nNested study (mean across outer folds; selected calibration and threshold)")
    print(f"{'Procedure':20s} {'AP':>8s} {'ROC-AUC':>8s} {'Macro F1':>9s} {'Brier':>8s} {'Denied recall':>13s}")
    for name, values in report["summary"].items():
        print(f"{name:20s} {values['average_precision']['mean']:8.4f} {values['roc_auc']['mean']:8.4f} "
              f"{values['macro_f1']['mean']:9.4f} {values['brier']['mean']:8.4f} {values['denied_recall']['mean']:13.4f}")
    print(f"Report: {path}")
    print("Model registry unchanged.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
