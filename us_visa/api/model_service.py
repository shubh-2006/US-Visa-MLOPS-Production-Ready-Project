"""Load and verify one trusted, pinned model per application process."""

from io import BytesIO
import platform
from threading import BoundedSemaphore
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier

from us_visa.api.schemas import PURPOSE
from us_visa.components.data_transformation import FEATURES, TARGET_MAP
from us_visa.components.model_trainer import FROZEN_CONFIG, denied_probability
from us_visa.registry.model_registry import (
    ModelRegistry, is_hash, parse_manifest, validate_reports, verify_bytes,
)
from us_visa.registry.storage import LocalStore, S3Store, read_limited


class StartupError(RuntimeError):
    """A safe diagnostic intended for the operator."""


class ModelBusy(RuntimeError):
    pass


def runtime_versions():
    return {
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "joblib": joblib.__version__,
    }


def verify_runtime(expected):
    actual = runtime_versions()
    mismatch = [
        name for name in ("scikit_learn", "numpy", "pandas", "joblib")
        if actual[name] != expected[name]
    ]
    if actual["python"].split(".")[:2] != expected["python"].split(".")[:2]:
        mismatch.append("python major/minor")
    if mismatch:
        raise StartupError("Model runtime differs from its training environment: " + ", ".join(mismatch))


def check_bundle(bundle, metadata, manifest):
    if (not isinstance(bundle, dict) or bundle.get("format_version") != 1
            or bundle.get("features") != FEATURES
            or bundle.get("target_map") != TARGET_MAP
            or bundle.get("dataset_sha256") != manifest["dataset_sha256"]
            or bundle.get("threshold") != metadata["experiment"]["threshold"]):
        raise StartupError("Serialized model does not match the validated model contract.")
    model = bundle.get("model")
    if (not isinstance(model, CalibratedClassifierCV)
            or model.method != "sigmoid"
            or not np.array_equal(model.classes_, [0, 1])
            or len(model.calibrated_classifiers_) != FROZEN_CONFIG["calibration"]["folds"]):
        raise StartupError("Unexpected calibrated model type or class mapping.")
    for calibrated in model.calibrated_classifiers_:
        classifier = calibrated.estimator.named_steps["model"]
        if not isinstance(classifier, RandomForestClassifier):
            raise StartupError("Unexpected benchmark classifier.")
        parameters = classifier.get_params()
        expected = {**FROZEN_CONFIG["model"], "random_state": FROZEN_CONFIG["seed"]}
        if any(parameters.get(name) != value for name, value in expected.items()):
            raise StartupError("Serialized classifier parameters differ from the frozen experiment.")
    return model


def load_model_service(settings):
    version = settings.model_version
    if not is_hash(version):
        raise StartupError("Set USVISA_MODEL_VERSION to a trusted full registry version.")
    if settings.backend not in ("cache", "local", "s3"):
        raise StartupError("USVISA_MODEL_BACKEND must be cache, local or s3.")
    directory = settings.cache_dir / version
    if settings.backend != "cache":
        store = (LocalStore(settings.registry_dir) if settings.backend == "local"
                 else S3Store(settings.bucket, settings.region))
        directory, _ = ModelRegistry(store, settings.cache_dir).fetch(version)

    try:
        manifest = parse_manifest(read_limited(directory / "manifest.json"), version)
        payloads = {}
        for name, descriptor in manifest["files"].items():
            data = read_limited(directory / name)
            verify_bytes(data, descriptor)
            payloads[name] = data
        metadata, evaluation = validate_reports(payloads, manifest)
    except FileNotFoundError as exc:
        raise StartupError("Pinned artifacts are missing. Fetch the trusted model version first.") from exc
    except (ValueError, KeyError, TypeError) as exc:
        raise StartupError("Pinned artifact integrity or contract verification failed.") from exc

    verify_runtime(metadata["versions"])
    # Never deserialize an unpinned object. Load the exact bytes already verified
    # above, not a path that could be replaced between hashing and deserialization.
    # The configured version must come from a trusted training/registry workflow.
    try:
        bundle = joblib.load(BytesIO(payloads["candidate.joblib"]))
        model = check_bundle(bundle, metadata, manifest)
    except StartupError:
        raise
    except Exception as exc:
        raise StartupError("Trusted candidate could not be deserialized or validated.") from exc

    service = ModelService(version, bundle["threshold"], model, metadata, evaluation)
    # Warm up with a fixed hypothetical scenario; do not use real applicant records.
    service.predict({
        "education_of_employee": "Bachelor's", "has_job_experience": "Y",
        "requires_job_training": "N", "no_of_employees": 2000, "yr_of_estab": 2000,
        "region_of_employment": "South", "prevailing_wage": 65000.0,
        "unit_of_wage": "Year", "full_time_position": "Y",
    })
    return service


class ModelService:
    def __init__(self, version, threshold, model, metadata, evaluation):
        self.version = version
        self.threshold = threshold
        self.model = model
        self.metadata = metadata
        self.evaluation = evaluation
        self.slots = BoundedSemaphore(2)

    def model_info(self):
        return {
            "version": self.version, "dataset_sha256": self.metadata["dataset_sha256"],
            "model_sha256": self.metadata["model_sha256"],
            "experiment_id": self.metadata["experiment"]["experiment_id"],
            "model_name": "Balanced Random Forest", "calibration": "Sigmoid",
            "threshold": self.threshold, "feature_names": FEATURES,
            "label_order": self.evaluation["label_order"], "trained_rows": self.metadata["trained_rows"],
            "training_config": self.metadata["experiment"],
            "runtime_versions": self.metadata["versions"], "validation": self.evaluation["validation"],
            "holdout": self.evaluation["holdout"], "purpose": PURPOSE,
        }

    def predict(self, features):
        if not self.slots.acquire(blocking=False):
            raise ModelBusy("The benchmark is busy; try again shortly.")
        try:
            start = perf_counter()
            frame = pd.DataFrame([features], columns=FEATURES)
            denied = float(denied_probability(self.model, frame)[0])
            return {
                "model_version": self.version,
                "predicted_historical_label": "Denied" if denied >= self.threshold else "Certified",
                "probabilities": {"certified": 1.0 - denied, "denied": denied},
                "classification_threshold": self.threshold,
                "inference_ms": round((perf_counter() - start) * 1000, 3),
                "purpose": PURPOSE,
            }
        finally:
            self.slots.release()
