"""Run only the read-only ingestion and data validation stages."""

import argparse
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from us_visa.components.data_ingestion import DataIngestion
from us_visa.components.data_validation import DataValidation
from us_visa.entity.config_entity import DataIngestionConfig, DataValidationConfig
from us_visa.utils.dataset_contract import read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("csv", "mongo"), required=True)
    parser.add_argument("--csv", default="notebook/EasyVisa.csv", help="Local CSV path.")
    args = parser.parse_args()

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8]
    output = Path("artifact") / "data_checks" / run_id
    try:
        ingestion = DataIngestion(DataIngestionConfig(
            data_ingestion_dir=str(output / "data_ingestion"),
            source=args.source,
            csv_file_path=args.csv,
        )).initiate_data_ingestion()
        validation = DataValidation(
            ingestion,
            DataValidationConfig(data_validation_dir=str(output / "data_validation")),
        ).initiate_data_validation()

        metadata = read_json(ingestion.metadata_file_path)
        quality = read_json(validation.quality_report_file_path)
        print(f"Source: {args.source}")
        print(f"Dataset: {metadata['row_count']:,} records")
        print("Fingerprint:", ingestion.dataset_sha256)
        for name, count in metadata["counts"].items():
            print(f"{name.capitalize()}: {count:,}")
        print("Data validation:", "PASSED" if validation.validation_status else "FAILED")
        for name, details in quality["splits"].items():
            for warning in details["warnings"]:
                print(f"WARNING [{name}]: {warning}")
        for error in quality["errors"]:
            print("ERROR:", error)
        print("Quality report:", validation.quality_report_file_path)
        print("Output:", output)
        return 0 if validation.validation_status else 1
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"Data check failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
