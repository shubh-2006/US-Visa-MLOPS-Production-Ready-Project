"""Evaluate a frozen candidate on unresampled historical partitions."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, classification_report, confusion_matrix,
    f1_score, recall_score, roc_auc_score,
)

from us_visa.components.data_transformation import FEATURES, TARGET_MAP, load_xy
from us_visa.components.model_trainer import denied_probability, file_sha256
from us_visa.entity.artifact_entity import ModelEvaluationArtifact
from us_visa.utils.dataset_contract import read_json, write_json


def subgroup_report(labels, predictions, groups, min_class_support=20):
    frame = pd.DataFrame({"actual": np.asarray(labels),
                          "predicted": np.asarray(predictions),
                          "continent": np.asarray(groups)})
    rows = []
    for group, subset in frame.groupby("continent", dropna=False):
        actual, pred = subset["actual"], subset["predicted"]
        tn, fp, fn, tp = map(int, confusion_matrix(actual, pred, labels=[0, 1]).ravel())
        certified, denied = tn + fp, fn + tp
        rows.append({
            "continent": str(group), "n": len(subset),
            "certified_n": certified, "denied_n": denied,
            "denied_recall": tp / denied if denied >= min_class_support else None,
            "false_denied_rate": fp / certified if certified >= min_class_support else None,
            "macro_f1": float(f1_score(actual, pred, average="macro", labels=[0, 1], zero_division=0))
                        if min(certified, denied) >= min_class_support else None,
        })
    return sorted(rows, key=lambda row: (-row["n"], row["continent"]))


def evaluate_partition(bundle, path):
    X, labels, frame = load_xy(path)
    scores = denied_probability(bundle["model"], X)
    predictions = (scores >= bundle["threshold"]).astype(int)
    return {
        "n": len(labels),
        "metrics": {
            "accuracy": float(accuracy_score(labels, predictions)),
            "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
            "denied_recall": float(recall_score(labels, predictions, zero_division=0)),
            "roc_auc": float(roc_auc_score(labels, scores)),
            "pr_auc": float(average_precision_score(labels, scores)),
            "brier": float(brier_score_loss(labels, scores)),
        },
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            labels, predictions, labels=[0, 1], target_names=["Certified", "Denied"],
            zero_division=0, output_dict=True,
        ),
        "subgroup_audit": subgroup_report(labels, predictions, frame["continent"]),
        "minimum_class_support_for_audit": 20,
    }


class ModelEvaluation:
    def __init__(self, model_eval_config, data_transformation_artifact, model_trainer_artifact):
        self.config = model_eval_config
        self.data = data_transformation_artifact
        self.trainer = model_trainer_artifact

    def initiate_model_evaluation(self):
        # Evaluate only the local artifact produced by this run; never unpickle remote data.
        metadata = read_json(self.trainer.metadata_file_path)
        if file_sha256(self.trainer.trained_model_file_path) != self.trainer.model_sha256:
            raise ValueError("Candidate artifact hash mismatch.")
        if metadata["model_sha256"] != self.trainer.model_sha256 or metadata["dataset_sha256"] != self.data.dataset_sha256:
            raise ValueError("Candidate metadata mismatch.")
        bundle = joblib.load(self.trainer.trained_model_file_path)
        if (bundle["format_version"] != 1 or bundle["features"] != FEATURES
                or bundle["target_map"] != TARGET_MAP or bundle["dataset_sha256"] != self.data.dataset_sha256
                or bundle["threshold"] != metadata["experiment"]["threshold"]):
            raise ValueError("Candidate contract mismatch.")
        report = {
            "experiment_id": metadata["experiment"]["experiment_id"],
            "dataset_sha256": self.data.dataset_sha256,
            "model_sha256": self.trainer.model_sha256,
            "threshold": bundle["threshold"],
            "label_order": ["Certified", "Denied"],
            "validation": evaluate_partition(bundle, self.data.validation_file_path),
            "holdout": None,
            "promotion_status": "not_promoted",
            "notes": [
                "The model and threshold were selected in the notebook, not by this evaluation.",
                "Holdout is a reproduction of the previously evaluated historical test, not a fresh external test.",
                "Continent is excluded from model features; aggregate disparities can remain.",
                "Not an immigration decision or eligibility assessment.",
            ],
        }
        if self.config.evaluate_holdout:
            report["holdout"] = evaluate_partition(bundle, self.data.test_file_path)
        path = Path(self.config.model_evaluation_dir) / "evaluation_report.json"
        write_json(path, report)
        return ModelEvaluationArtifact(str(path), self.config.evaluate_holdout)
