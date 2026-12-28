from dataclasses import dataclass


@dataclass
class DataIngestionArtifact:
    trained_file_path: str
    test_file_path: str
    validation_file_path: str
    feature_store_file_path: str
    split_manifest_path: str
    metadata_file_path: str
    dataset_sha256: str


@dataclass
class DataValidationArtifact:
    validation_status: bool
    message: str
    drift_report_file_path: str | None = None
    quality_report_file_path: str | None = None


@dataclass
class DataTransformationArtifact:
    train_file_path: str
    validation_file_path: str
    test_file_path: str
    feature_contract_file_path: str
    dataset_sha256: str


@dataclass
class ModelTrainerArtifact:
    trained_model_file_path: str
    metadata_file_path: str
    model_sha256: str


@dataclass
class ModelEvaluationArtifact:
    report_file_path: str
    holdout_evaluated: bool


@dataclass
class ModelPusherArtifact:
    bucket_name: str
    s3_model_path: str
