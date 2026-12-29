import os
from dataclasses import dataclass, field
from datetime import datetime

from us_visa.constants import (
    ARTIFACT_DIR,
    DATA_INGESTION_COLLECTION_NAME,
    DATA_INGESTION_DIR_NAME,
    DATA_INGESTION_FEATURE_STORE_DIR,
    DATA_INGESTION_INGESTED_DIR,
    DATA_TRANSFORMATION_DIR_NAME,
    DATA_VALIDATION_DIR_NAME,
    FILE_NAME,
    MODEL_BUCKET_NAME,
    MODEL_FILE_NAME,
    MODEL_TRAINER_DIR_NAME,
    MODEL_TRAINER_MODEL_CONFIG_FILE_PATH,
    PIPELINE_NAME,
    SCHEMA_FILE_PATH,
    TEST_FILE_NAME,
    TRAIN_FILE_NAME,
)

TIMESTAMP: str = datetime.now().strftime("%m_%d_%Y_%H_%M_%S")


@dataclass
class TrainingPipelineConfig:
    pipeline_name: str = PIPELINE_NAME
    artifact_dir: str = os.path.join(ARTIFACT_DIR, TIMESTAMP)
    timestamp: str = TIMESTAMP


training_pipeline_config: TrainingPipelineConfig = TrainingPipelineConfig()


@dataclass
class DataIngestionConfig:
    data_ingestion_dir: str = os.path.join(training_pipeline_config.artifact_dir, DATA_INGESTION_DIR_NAME)
    source: str = "mongo"
    collection_name: str = DATA_INGESTION_COLLECTION_NAME
    csv_file_path: str = os.path.join("notebook", FILE_NAME)
    schema_file_path: str = SCHEMA_FILE_PATH
    split_manifest_path: str = os.path.join("config", "split_manifest.json")
    feature_store_file_path: str = field(init=False)
    training_file_path: str = field(init=False)
    validation_file_path: str = field(init=False)
    testing_file_path: str = field(init=False)
    metadata_file_path: str = field(init=False)

    def __post_init__(self):
        if self.source not in ("mongo", "csv"):
            raise ValueError("Data source must be 'mongo' or 'csv'.")
        feature_store = os.path.join(self.data_ingestion_dir, DATA_INGESTION_FEATURE_STORE_DIR)
        ingested = os.path.join(self.data_ingestion_dir, DATA_INGESTION_INGESTED_DIR)
        self.feature_store_file_path = os.path.join(feature_store, FILE_NAME)
        self.training_file_path = os.path.join(ingested, TRAIN_FILE_NAME)
        self.validation_file_path = os.path.join(ingested, "validation.csv")
        self.testing_file_path = os.path.join(ingested, TEST_FILE_NAME)
        self.metadata_file_path = os.path.join(self.data_ingestion_dir, "ingestion_metadata.json")


@dataclass
class DataValidationConfig:
    data_validation_dir: str = os.path.join(training_pipeline_config.artifact_dir, DATA_VALIDATION_DIR_NAME)
    schema_file_path: str = SCHEMA_FILE_PATH
    quality_report_file_path: str = field(init=False)

    def __post_init__(self):
        self.quality_report_file_path = os.path.join(self.data_validation_dir, "quality_report.json")


@dataclass
class DataTransformationConfig:
    data_transformation_dir: str = os.path.join(training_pipeline_config.artifact_dir, DATA_TRANSFORMATION_DIR_NAME)


@dataclass
class ModelTrainerConfig:
    model_trainer_dir: str = os.path.join(training_pipeline_config.artifact_dir, MODEL_TRAINER_DIR_NAME)
    model_config_file_path: str = MODEL_TRAINER_MODEL_CONFIG_FILE_PATH


@dataclass
class ModelEvaluationConfig:
    model_evaluation_dir: str = os.path.join(training_pipeline_config.artifact_dir, "model_evaluation")
    evaluate_holdout: bool = False


@dataclass
class ModelPusherConfig:
    """Legacy config; automatic promotion is intentionally disabled."""

    bucket_name: str = MODEL_BUCKET_NAME
    s3_model_key_path: str = MODEL_FILE_NAME
