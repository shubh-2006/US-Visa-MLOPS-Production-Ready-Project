"""Orchestrate the local historical benchmark without cloud model promotion."""

from datetime import datetime
from pathlib import Path
from uuid import uuid4

from us_visa.components.data_ingestion import DataIngestion
from us_visa.components.data_validation import DataValidation
from us_visa.components.data_transformation import DataTransformation
from us_visa.components.model_trainer import ModelTrainer
from us_visa.components.model_evaluation import ModelEvaluation
from us_visa.entity.config_entity import (
    DataIngestionConfig, DataValidationConfig, DataTransformationConfig,
    ModelTrainerConfig, ModelEvaluationConfig,
)
from us_visa.utils.dataset_contract import write_json


class TrainPipeline:
    def run_pipeline(self):
        # The old GET /train endpoint calls this method. Do not train on request.
        raise RuntimeError("Web-triggered training is disabled. Use python -m scripts.train_candidate.")

    def run_local_experiment(self, source="csv", csv_path="notebook/EasyVisa.csv",
                             evaluate_holdout=False):
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8]
        root = Path("artifact") / "experiments" / run_id
        root.mkdir(parents=True, exist_ok=False)
        print("Run:", root, flush=True)
        ingestion = DataIngestion(DataIngestionConfig(
            data_ingestion_dir=str(root / "data_ingestion"), source=source,
            csv_file_path=csv_path,
        )).initiate_data_ingestion()
        validation = DataValidation(
            ingestion, DataValidationConfig(data_validation_dir=str(root / "data_validation")),
        ).initiate_data_validation()
        if not validation.validation_status:
            raise ValueError("Data validation failed; inspect the quality report.")
        print("Data validation: PASSED", flush=True)
        data = DataTransformation(
            ingestion, DataTransformationConfig(data_transformation_dir=str(root / "data_transformation")),
            validation,
        ).initiate_data_transformation()
        print("Fitting frozen balanced Random Forest with sigmoid calibration...", flush=True)
        trainer = ModelTrainer(
            data, ModelTrainerConfig(model_trainer_dir=str(root / "model_trainer")),
        ).initiate_model_trainer()
        print("Local candidate saved. Evaluating...", flush=True)
        evaluation = ModelEvaluation(
            ModelEvaluationConfig(model_evaluation_dir=str(root / "model_evaluation"),
                                  evaluate_holdout=evaluate_holdout),
            data, trainer,
        ).initiate_model_evaluation()
        write_json(root / "run_summary.json", {
            "status": "completed",
            "source": source,
            "dataset_sha256": ingestion.dataset_sha256,
            "model_sha256": trainer.model_sha256,
            "holdout_evaluated": evaluation.holdout_evaluated,
            "candidate": trainer.trained_model_file_path,
            "evaluation_report": evaluation.report_file_path,
            "promotion_status": "not_promoted",
        })
        return root, evaluation
