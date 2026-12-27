"""Fetch the dataset and restore the frozen notebook split."""

import hashlib
import logging
from pathlib import Path

import pandas as pd

from us_visa.entity.artifact_entity import DataIngestionArtifact
from us_visa.entity.config_entity import DataIngestionConfig
from us_visa.utils.dataset_contract import (
    expected_columns, read_json, read_schema, split_from_manifest, write_json
)

logger = logging.getLogger(__name__)


class DataIngestion:
    def __init__(self, data_ingestion_config: DataIngestionConfig | None = None):
        self.data_ingestion_config = data_ingestion_config or DataIngestionConfig()

    def _load_source(self) -> pd.DataFrame:
        config = self.data_ingestion_config
        if config.source == "csv":
            return pd.read_csv(config.csv_file_path)

        from us_visa.data_access.usvisa_data import USvisaData

        return USvisaData().export_collection_as_dataframe(config.collection_name)

    def initiate_data_ingestion(self) -> DataIngestionArtifact:
        config = self.data_ingestion_config
        frame = self._load_source()
        schema = read_schema(config.schema_file_path)
        manifest = read_json(config.split_manifest_path)

        # Validate contents and membership before writing any split artifacts.
        splits, fingerprint = split_from_manifest(frame, schema, manifest)
        targets = {
            "train": config.training_file_path,
            "validation": config.validation_file_path,
            "test": config.testing_file_path,
        }
        raw_path = Path(config.feature_store_file_path)
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        frame[expected_columns(schema)].to_csv(raw_path, index=False)
        for name, split in splits.items():
            path = Path(targets[name])
            path.parent.mkdir(parents=True, exist_ok=True)
            split.to_csv(path, index=False)

        source_file_hash = (
            hashlib.sha256(Path(config.csv_file_path).read_bytes()).hexdigest()
            if config.source == "csv" else None
        )
        metadata = {
            "source": config.source,
            "row_count": len(frame),
            "dataset_sha256": fingerprint,
            "source_csv_sha256": source_file_hash,
            "manifest_source_csv_sha256": manifest["source_csv_sha256"],
            "split_manifest": str(config.split_manifest_path),
            "counts": {name: len(split) for name, split in splits.items()},
        }
        write_json(config.metadata_file_path, metadata)
        logger.info("Ingestion completed: %s", metadata["counts"])

        return DataIngestionArtifact(
            trained_file_path=config.training_file_path,
            test_file_path=config.testing_file_path,
            validation_file_path=config.validation_file_path,
            feature_store_file_path=config.feature_store_file_path,
            split_manifest_path=config.split_manifest_path,
            metadata_file_path=config.metadata_file_path,
            dataset_sha256=fingerprint,
        )
