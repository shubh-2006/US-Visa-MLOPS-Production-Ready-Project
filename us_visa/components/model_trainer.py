"""Fit the frozen notebook candidate locally; no test or cloud access."""

import hashlib
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

from us_visa.components.data_transformation import FEATURES, TARGET_MAP, load_xy, make_pipeline
from us_visa.entity.artifact_entity import ModelTrainerArtifact
from us_visa.utils.dataset_contract import write_json

FROZEN_CONFIG = {
    "experiment_id": "easyvisa-rf-sigmoid-v1",
    "seed": 42,
    "calibration": {"method": "sigmoid", "folds": 3},
    "threshold": 0.4,
    "model": {"n_estimators": 100, "max_depth": 14, "min_samples_leaf": 5,
              "class_weight": "balanced_subsample", "n_jobs": 2},
}


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_experiment_config(path):
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if config != FROZEN_CONFIG:
        raise ValueError("Config differs from the frozen experiment. Define a new benchmark before tuning.")
    return config


def make_candidate(config):
    base = make_pipeline(RandomForestClassifier(random_state=config["seed"], **config["model"]))
    return CalibratedClassifierCV(
        estimator=base,
        method=config["calibration"]["method"],
        cv=StratifiedKFold(n_splits=config["calibration"]["folds"],
                           shuffle=True, random_state=config["seed"]),
        n_jobs=1,
        ensemble=True,
    )


def denied_probability(model, features):
    index = np.flatnonzero(model.classes_ == TARGET_MAP["Denied"])
    if len(index) != 1:
        raise ValueError("Expected a binary Certified/Denied model.")
    probabilities = model.predict_proba(features)[:, index[0]]
    if not np.isfinite(probabilities).all() or not np.logical_and(probabilities >= 0, probabilities <= 1).all():
        raise ValueError("Invalid model probabilities.")
    return probabilities


class ModelTrainer:
    def __init__(self, data_transformation_artifact, model_trainer_config):
        self.data = data_transformation_artifact
        self.config = model_trainer_config

    def initiate_model_trainer(self):
        config = load_experiment_config(self.config.model_config_file_path)
        X_train, y_train, _ = load_xy(self.data.train_file_path)
        model = make_candidate(config)
        model.fit(X_train, y_train)

        directory = Path(self.config.model_trainer_dir)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "candidate.joblib"
        # A new format deliberately separate from legacy S3 model.pkl.
        joblib.dump({"format_version": 1, "model": model,
                     "threshold": config["threshold"],
                     "features": FEATURES, "target_map": TARGET_MAP,
                     "dataset_sha256": self.data.dataset_sha256}, path, compress=3)
        digest = file_sha256(path)
        metadata_path = directory / "model_metadata.json"
        write_json(metadata_path, {
            "experiment": config,
            "dataset_sha256": self.data.dataset_sha256,
            "split_manifest_contract": "frozen case ID membership",
            "model_sha256": digest,
            "trained_rows": len(X_train),
            "features": FEATURES,
            "target_map": TARGET_MAP,
            "versions": {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                         "numpy": np.__version__, "pandas": pd.__version__, "joblib": joblib.__version__},
            "intended_use": "retrospective educational benchmark only",
            "promotion_status": "not_promoted",
        })
        return ModelTrainerArtifact(str(path), str(metadata_path), digest)
