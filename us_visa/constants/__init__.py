"""Shared paths and defaults for the historical benchmark."""

import os

DATABASE_NAME = "US_VISA"
MONGODB_URL_KEY = "MONGODB_URL"

PIPELINE_NAME = "usvisa"
ARTIFACT_DIR = "artifact"
TRAIN_FILE_NAME = "train.csv"
TEST_FILE_NAME = "test.csv"
FILE_NAME = "EasyVisa.csv"
SCHEMA_FILE_PATH = os.path.join("config", "schema.yaml")

DATA_INGESTION_COLLECTION_NAME = "visa_data"
DATA_INGESTION_DIR_NAME = "data_ingestion"
DATA_INGESTION_FEATURE_STORE_DIR = "feature_store"
DATA_INGESTION_INGESTED_DIR = "ingested"
DATA_VALIDATION_DIR_NAME = "data_validation"
DATA_TRANSFORMATION_DIR_NAME = "data_transformation"
MODEL_TRAINER_DIR_NAME = "model_trainer"
MODEL_TRAINER_MODEL_CONFIG_FILE_PATH = os.path.join("config", "model.yaml")

REGION_NAME = "us-east-1"
MODEL_BUCKET_NAME = "usvisa-model2024-in-2026"
# Legacy object name retained for the disabled promotion entry point.
MODEL_FILE_NAME = "model.pkl"
