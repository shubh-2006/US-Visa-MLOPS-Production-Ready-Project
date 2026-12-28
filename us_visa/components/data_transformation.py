"""One preprocessing contract for training and the historical benchmark."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from us_visa.entity.artifact_entity import DataTransformationArtifact
from us_visa.utils.dataset_contract import read_json, write_json

NUMERIC_FEATURES = ["no_of_employees", "yr_of_estab", "prevailing_wage"]
CATEGORICAL_FEATURES = [
    "education_of_employee", "has_job_experience", "requires_job_training",
    "region_of_employment", "unit_of_wage", "full_time_position",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_MAP = {"Certified": 0, "Denied": 1}


def clean_features(frame):
    """Select model inputs and mark invalid employee counts as missing."""
    missing = set(FEATURES) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing model features: {sorted(missing)}")
    features = frame[FEATURES].copy()
    for name in NUMERIC_FEATURES:
        features[name] = pd.to_numeric(features[name], errors="raise").astype(float)
    features.loc[features["no_of_employees"].le(0), "no_of_employees"] = np.nan
    return features


def make_preprocessor():
    return ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), NUMERIC_FEATURES),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), CATEGORICAL_FEATURES),
    ], remainder="drop")


def make_pipeline(classifier):
    # The calibrated classifier clones the entire pipeline for each fold.
    # No imputer, scaler or encoder sees a validation/test row during fitting.
    return Pipeline([
        ("clean", FunctionTransformer(clean_features, validate=False)),
        ("preprocess", make_preprocessor()),
        ("model", classifier),
    ])


def load_xy(path):
    frame = pd.read_csv(path)
    labels = frame["case_status"].map(TARGET_MAP)
    if labels.isna().any():
        raise ValueError("Unknown target labels.")
    # Continent is retained in the evaluation frame, never in model features.
    return frame[FEATURES], labels.astype(int), frame


class DataTransformation:
    def __init__(self, data_ingestion_artifact, data_transformation_config, data_validation_artifact):
        self.ingestion = data_ingestion_artifact
        self.config = data_transformation_config
        self.validation = data_validation_artifact

    def initiate_data_transformation(self):
        if not self.validation.validation_status:
            raise ValueError("Cannot train on data that failed validation.")
        quality = read_json(self.validation.quality_report_file_path)
        if not quality["validation_status"] or quality["dataset_sha256"] != self.ingestion.dataset_sha256:
            raise ValueError("Data quality report does not match ingestion.")
        path = Path(self.config.data_transformation_dir) / "feature_contract.json"
        write_json(path, {
            "contract_version": 1,
            "dataset_sha256": self.ingestion.dataset_sha256,
            "numeric_features": NUMERIC_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
            "excluded": {"case_id": "identifier", "continent": "aggregate audit only",
                         "case_status": "target"},
            "target_map": TARGET_MAP,
            "nonpositive_employee_count": "missing; training-fold median imputation",
            "preprocessing_fit": "inside each training fold",
            "resampling": "none",
        })
        # Pass raw validated splits, not globally fitted arrays.
        return DataTransformationArtifact(
            train_file_path=self.ingestion.trained_file_path,
            validation_file_path=self.ingestion.validation_file_path,
            test_file_path=self.ingestion.test_file_path,
            feature_contract_file_path=str(path),
            dataset_sha256=self.ingestion.dataset_sha256,
        )
