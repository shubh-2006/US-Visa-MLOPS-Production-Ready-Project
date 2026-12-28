"""Typed request and response contracts for hypothetical historical scenarios."""

from typing import Literal, Union
from math import isfinite

from pydantic import BaseModel, StrictFloat, StrictInt, conint, Field

if hasattr(BaseModel, "model_validate"):
    from pydantic import ConfigDict, field_validator as validate_field
else:
    from pydantic import validator as validate_field

PURPOSE = (
    "Historical EasyVisa benchmark demonstration only. This is not a visa eligibility "
    "assessment, official decision, or prediction of a real applicant's outcome."
)


class PredictionRequest(BaseModel):
    if hasattr(BaseModel, "model_validate"):
        model_config = ConfigDict(extra="forbid")
    else:
        class Config:
            extra = "forbid"

    education_of_employee: Literal["Bachelor's", "Master's", "High School", "Doctorate"]
    has_job_experience: Literal["Y", "N"]
    requires_job_training: Literal["Y", "N"]
    no_of_employees: conint(strict=True, ge=1, le=602069)
    yr_of_estab: conint(strict=True, ge=1800, le=2016)
    region_of_employment: Literal["Northeast", "South", "West", "Midwest", "Island"]
    prevailing_wage: Union[StrictInt, StrictFloat] = Field(
        description="Positive historical wage in the stated unit, within the observed benchmark range."
    )
    unit_of_wage: Literal["Year", "Hour", "Week", "Month"]
    full_time_position: Literal["Y", "N"]

    @validate_field("prevailing_wage")
    def validate_wage(cls, value):
        if not isfinite(value) or not 2.1367 <= value <= 319210.27:
            raise ValueError("Wage must be between 2.1367 and 319210.27 in the specified unit.")
        return value


class HealthResponse(BaseModel):
    status: Literal["ok"]


class ReadinessResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    model_version: str | None = None
    reason: str | None = None


class ErrorResponse(BaseModel):
    detail: str


class Metrics(BaseModel):
    accuracy: float
    macro_f1: float
    balanced_accuracy: float
    denied_recall: float
    roc_auc: float
    pr_auc: float
    brier: float


class SubgroupAudit(BaseModel):
    continent: str
    n: int
    certified_n: int
    denied_n: int
    denied_recall: float | None
    false_denied_rate: float | None
    macro_f1: float | None


class PartitionSummary(BaseModel):
    n: int
    metrics: Metrics
    confusion_matrix: list[list[int]]
    subgroup_audit: list[SubgroupAudit]
    minimum_class_support_for_audit: int


class ForestConfig(BaseModel):
    n_estimators: int
    max_depth: int
    min_samples_leaf: int
    class_weight: str
    n_jobs: int


class CalibrationConfig(BaseModel):
    method: Literal["sigmoid"]
    folds: int


class TrainingConfig(BaseModel):
    experiment_id: str
    seed: int
    calibration: CalibrationConfig
    threshold: float
    model: ForestConfig


class ModelInfoResponse(BaseModel):
    version: str
    dataset_sha256: str
    model_sha256: str
    experiment_id: str
    model_name: str
    calibration: str
    threshold: float
    feature_names: list[str]
    label_order: list[str]
    trained_rows: int
    training_config: TrainingConfig
    runtime_versions: dict[str, str]
    validation: PartitionSummary
    holdout: PartitionSummary
    purpose: str = PURPOSE


class HistoricalProbabilities(BaseModel):
    certified: float
    denied: float


class PredictionResponse(BaseModel):
    model_version: str
    predicted_historical_label: Literal["Certified", "Denied"]
    probabilities: HistoricalProbabilities
    classification_threshold: float
    inference_ms: float
    purpose: str = PURPOSE
