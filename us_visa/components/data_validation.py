"""Validate the saved splits and write an auditable data-quality report."""

import logging

import pandas as pd

from us_visa.entity.artifact_entity import DataIngestionArtifact, DataValidationArtifact
from us_visa.entity.config_entity import DataValidationConfig
from us_visa.utils.dataset_contract import check_frame, read_json, read_schema, verify_manifest, write_json

logger = logging.getLogger(__name__)


class DataValidation:
    def __init__(self, data_ingestion_artifact: DataIngestionArtifact, data_validation_config: DataValidationConfig):
        self.data_ingestion_artifact = data_ingestion_artifact
        self.data_validation_config = data_validation_config

    def initiate_data_validation(self) -> DataValidationArtifact:
        artifact = self.data_ingestion_artifact
        config = self.data_validation_config
        schema = read_schema(config.schema_file_path)
        manifest = read_json(artifact.split_manifest_path)
        paths = {
            "train": artifact.trained_file_path,
            "validation": artifact.validation_file_path,
            "test": artifact.test_file_path,
        }
        errors = []
        split_reports = {}
        frames = {}
        for name, path in paths.items():
            frame = pd.read_csv(path)
            frames[name] = frame
            split_errors, warnings = check_frame(frame, schema)
            if "case_id" in frame and frame["case_id"].tolist() != manifest["splits"][name]:
                split_errors.append("Case IDs or ordering differ from the frozen split.")
            errors.extend(f"{name}: {error}" for error in split_errors)
            split_reports[name] = {
                "row_count": len(frame),
                "errors": split_errors,
                "warnings": warnings,
                "target_counts": (
                    {str(k): int(v) for k, v in frame["case_status"].value_counts().items()}
                    if "case_status" in frame else {}
                ),
            }

        if not errors:
            try:
                actual = verify_manifest(pd.concat(frames.values(), ignore_index=True), schema, manifest)
                if actual != artifact.dataset_sha256:
                    errors.append("Saved split fingerprint differs from ingestion.")
                raw = pd.read_csv(artifact.feature_store_file_path)
                if verify_manifest(raw, schema, manifest) != actual:
                    errors.append("Feature store differs from the saved splits.")
            except ValueError as exc:
                errors.append(str(exc))

        report = {
            "validation_status": not errors,
            "dataset_sha256": artifact.dataset_sha256,
            "splits": split_reports,
            "errors": errors,
            "drift": {
                "status": "not_evaluated",
                "reason": "Random partitions from one historical snapshot are not a temporal drift comparison.",
            },
        }
        write_json(config.quality_report_file_path, report)
        message = "Data contract and split membership verified." if not errors else "Data validation failed."
        logger.info(message)
        return DataValidationArtifact(
            validation_status=not errors,
            message=message,
            quality_report_file_path=config.quality_report_file_path,
        )
