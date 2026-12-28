"""Reproduce the notebook's frozen historical model in a local run."""

import argparse
from us_visa.pipline.training_pipeline import TrainPipeline
from us_visa.utils.dataset_contract import read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("csv", "mongo"), required=True)
    parser.add_argument("--csv", default="notebook/EasyVisa.csv")
    parser.add_argument("--evaluate-holdout", action="store_true",
                        help="Reproduce the already evaluated notebook holdout; do not tune against it.")
    args = parser.parse_args()
    root, evaluation = TrainPipeline().run_local_experiment(
        source=args.source, csv_path=args.csv, evaluate_holdout=args.evaluate_holdout,
    )
    report = read_json(evaluation.report_file_path)
    print("Fingerprint:", report["dataset_sha256"])
    print("Threshold:", report["threshold"])
    for name in ("validation", "holdout"):
        partition = report[name]
        if partition is None:
            print(f"{name.capitalize()}: not evaluated")
            continue
        print(f"{name.capitalize()} ({partition['n']:,} rows):")
        for metric, value in partition["metrics"].items():
            print(f"  {metric}: {value:.4f}")
        print("  Confusion matrix (Certified, Denied):", partition["confusion_matrix"])
    print("Output:", root)
    print("Evaluation report:", evaluation.report_file_path)
    print("S3 promotion: disabled")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
