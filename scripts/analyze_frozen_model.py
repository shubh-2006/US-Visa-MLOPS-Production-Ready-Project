"""Reproduce registered metrics and generate aggregate, read-only diagnostics."""

import argparse
from dataclasses import replace
from datetime import datetime
from pathlib import Path
import uuid

from us_visa.api.config import Settings
from us_visa.api.model_service import load_model_service, runtime_versions
from us_visa.experiments.diagnostics import load_partitions, run_diagnostics
from us_visa.utils.dataset_contract import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default="notebook/EasyVisa.csv")
    parser.add_argument("--version", help="Trusted full registry version (defaults to USVISA_MODEL_VERSION).")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--permutations", type=int, default=8)
    args = parser.parse_args()
    if args.bootstrap < 2 or args.permutations < 2:
        parser.error("At least two bootstrap and permutation repetitions are required.")
    settings = Settings.from_env()
    # Diagnostics must read the verified cache and never write to S3.
    settings = replace(settings, model_version=args.version or settings.model_version, backend="cache")
    partitions, fingerprint = load_partitions(args.csv)
    service = load_model_service(settings)
    print(f"Pinned registry version: {service.version}")
    print(f"Dataset fingerprint: {fingerprint}")
    print(f"Frozen threshold: {service.threshold}")
    report = run_diagnostics(service, partitions, fingerprint, args.bootstrap, args.permutations,
                             progress=lambda msg: print(msg, flush=True))
    report.update({
        "report_version": 1, "experiment_id": "easyvisa-frozen-diagnostics-v1",
        "versions": runtime_versions(),
        "limitations": [
            "Conditional 95% row-bootstrap intervals assume independent rows; they exclude model-fitting and temporal uncertainty.",
            "Group rate intervals are Wilson intervals, with a minimum actual class support of 20; they do not establish fairness.",
            "The historical holdout has been evaluated previously; no model or threshold is selected from these diagnostics.",
            "Permutation and reweighting analyses use validation only; results are descriptive, not causal or applicant-level predictions.",
        ],
    })
    path = Path("artifact/model_diagnostics") / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]) / "diagnostics_report.json"
    write_json(path, report)
    for name in ("validation", "holdout"):
        print(f"\n{name.capitalize()} (fixed model, 95% bootstrap intervals):")
        for metric in ("macro_f1", "average_precision", "roc_auc", "brier", "denied_recall"):
            r = report[name]["confidence_intervals"]["metrics"][metric]
            print(f"  {metric}: {r['estimate']:.4f} [{r['lower']:.4f}, {r['upper']:.4f}]")
        print(f"  10-bin ECE: {report[name]['calibration']['ece']:.4f}")
    print("\nValidation reweighting stress tests (fixed threshold):")
    for row in report["distribution_stress"]["scenarios"]:
        m = row["metrics"]
        print(f"  {row['scenario']}: AP={m['average_precision']:.4f}, macro F1={m['macro_f1']:.4f}, Brier={m['brier']:.4f}")
    print(f"Report: {path}")
    print("No training, selection, promotion or S3 writes performed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
