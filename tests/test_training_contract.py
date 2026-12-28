import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from us_visa.components.data_transformation import (
    FEATURES, TARGET_MAP, clean_features, make_pipeline, DataTransformation,
)
from us_visa.components.model_trainer import (
    FROZEN_CONFIG, ModelTrainer, denied_probability, file_sha256, load_experiment_config,
)
from us_visa.components.model_evaluation import ModelEvaluation, evaluate_partition, subgroup_report
from us_visa.components.model_pusher import ModelPusher
from us_visa.entity.artifact_entity import DataTransformationArtifact, DataValidationArtifact
from us_visa.entity.config_entity import ModelTrainerConfig, ModelEvaluationConfig
from us_visa.pipline.training_pipeline import TrainPipeline
from us_visa.utils.dataset_contract import read_json


def fixture(n=60):
    i = np.arange(n)
    return pd.DataFrame({
        "case_id": [f"case-{number}" for number in i],
        "continent": np.where(i % 2, "Asia", "Europe"),
        "education_of_employee": np.where(i % 2, "Bachelor's", "Master's"),
        "has_job_experience": np.where(i % 3, "Y", "N"),
        "requires_job_training": "N",
        "no_of_employees": np.where(i == 0, -1, 50 + i),
        "yr_of_estab": 1950 + i,
        "region_of_employment": "South",
        "prevailing_wage": 2000.0 + i * 35,
        "unit_of_wage": "Year",
        "full_time_position": "Y",
        "case_status": np.where(i % 2, "Denied", "Certified"),
    })


class TrainingContractTests(unittest.TestCase):
    def test_cleaner_excludes_identifier_and_continent(self):
        data = fixture()
        original = data.copy()
        cleaned = clean_features(data)
        self.assertEqual(cleaned.columns.tolist(), FEATURES)
        self.assertTrue(np.isnan(cleaned.loc[0, "no_of_employees"]))
        pd.testing.assert_frame_equal(data, original)

    def test_fold_fit_and_unknown_category(self):
        frame = fixture()
        model = make_pipeline(RandomForestClassifier(n_estimators=4, random_state=42))
        model.fit(frame, frame["case_status"].map(TARGET_MAP))
        expected = frame.loc[frame["no_of_employees"] > 0, "no_of_employees"].median()
        imputer = model.named_steps["preprocess"].named_transformers_["numeric"].named_steps["imputer"]
        self.assertAlmostEqual(imputer.statistics_[0], expected)
        changed = frame.iloc[:2].copy()
        changed["region_of_employment"] = "unseen"
        probabilities = denied_probability(model, changed)
        self.assertTrue(np.isfinite(probabilities).all())
        self.assertAlmostEqual(imputer.statistics_[0], expected)

    def test_continent_does_not_change_predictions(self):
        frame = fixture()
        model = make_pipeline(RandomForestClassifier(n_estimators=5, random_state=42))
        model.fit(frame, frame["case_status"].map(TARGET_MAP))
        modified = frame.copy()
        modified["continent"] = "different"
        modified["case_id"] = "different"
        np.testing.assert_array_equal(denied_probability(model, frame), denied_probability(model, modified))

    def test_frozen_config_rejects_tuning(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.yaml"
            path.write_text("threshold: 0.8", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_experiment_config(path)
        self.assertEqual(load_experiment_config("config/model.yaml"), FROZEN_CONFIG)

    def test_transform_rejects_invalid_data(self):
        with self.assertRaises(ValueError):
            DataTransformation(None, None, DataValidationArtifact(False, "invalid")).initiate_data_transformation()

    def test_subgroup_minimum_support(self):
        row = subgroup_report([0, 1], [1, 1], ["Asia", "Asia"])[0]
        self.assertIsNone(row["denied_recall"])
        self.assertIsNone(row["false_denied_rate"])
        self.assertIsNone(row["macro_f1"])

    def test_web_training_and_model_promotion_disabled(self):
        with self.assertRaises(RuntimeError):
            TrainPipeline().run_pipeline()
        with self.assertRaises(RuntimeError):
            ModelPusher(None, None).initiate_model_pusher()

    def test_training_evaluation_and_serialization(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train, val, test = [root / name for name in ("train.csv", "val.csv", "test.csv")]
            fixture().to_csv(train, index=False)
            # The training component must succeed without validation/test files.
            data = DataTransformationArtifact(str(train), str(val), str(test), "", "fixture")
            artifact = ModelTrainer(data, ModelTrainerConfig(model_trainer_dir=str(root / "model"))).initiate_model_trainer()
            self.assertEqual(file_sha256(artifact.trained_model_file_path), artifact.model_sha256)
            bundle = joblib.load(artifact.trained_model_file_path)
            self.assertEqual(bundle["threshold"], .4)
            self.assertEqual(bundle["target_map"], TARGET_MAP)
            self.assertEqual(len(bundle["model"].calibrated_classifiers_), 3)
            fixture(24).to_csv(val, index=False)
            # Validation-only evaluation must succeed without the test file.
            evaluation = ModelEvaluation(ModelEvaluationConfig(str(root / "val_report")), data, artifact).initiate_model_evaluation()
            report = read_json(evaluation.report_file_path)
            self.assertIsNone(report["holdout"])
            self.assertEqual(sum(map(sum, report["validation"]["confusion_matrix"])), 24)
            fixture(20).to_csv(test, index=False)
            evaluation = ModelEvaluation(ModelEvaluationConfig(str(root / "test_report"), True), data, artifact).initiate_model_evaluation()
            report = read_json(evaluation.report_file_path)
            self.assertEqual(report["holdout"]["n"], 20)
            self.assertEqual(report["promotion_status"], "not_promoted")
            # Tampered artifacts should be rejected before any deserialization.
            with open(artifact.trained_model_file_path, "ab") as out:
                out.write(b"tampered")
            with patch("us_visa.components.model_evaluation.joblib.load") as loader:
                with self.assertRaisesRegex(ValueError, "hash mismatch"):
                    ModelEvaluation(ModelEvaluationConfig(str(root / "tampered")), data, artifact).initiate_model_evaluation()
                loader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
