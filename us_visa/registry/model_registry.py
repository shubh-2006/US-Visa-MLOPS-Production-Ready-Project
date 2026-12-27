"""Content-addressed registry for reviewed historical-model candidates.

No deserialization or inference occurs here. Hashes verify integrity, not trust:
only artifacts produced by the trusted training workflow should be loaded later.
"""

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from uuid import uuid4

from us_visa.components.data_transformation import FEATURES, TARGET_MAP
from us_visa.components.model_trainer import FROZEN_CONFIG
from us_visa.registry.storage import (
    PREFIX, MAX_BYTES, ObjectMissing, RegistryConflict, atomic_write, read_limited,
)
from us_visa.utils.dataset_contract import DEFAULT_MANIFEST, read_json

FILES = {
    "candidate.joblib": "model_trainer/candidate.joblib",
    "model_metadata.json": "model_trainer/model_metadata.json",
    "evaluation_report.json": "model_evaluation/evaluation_report.json",
}
POINTER_KEY = f"{PREFIX}/benchmark-active.json"
HEX = re.compile(r"[0-9a-f]{64}")
RUN = re.compile(r"[0-9]{8}_[0-9]{6}_[0-9a-f]{8}")
METRICS = ("accuracy", "macro_f1", "balanced_accuracy", "denied_recall", "roc_auc", "pr_auc", "brier")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical_json(data):
    return (json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def is_hash(value):
    return isinstance(value, str) and HEX.fullmatch(value) is not None


def version_key(version, name):
    require(is_hash(version), "Expected a full 64-character registry version.")
    require(name in (*FILES, "manifest.json"), "Unknown registry file.")
    return f"{PREFIX}/versions/{version}/{name}"


def verify_partition(partition, expected_count):
    require(isinstance(partition, dict) and partition.get("n") == expected_count,
            "Evaluation must cover the complete frozen partition.")
    matrix = partition.get("confusion_matrix")
    require(isinstance(matrix, list) and len(matrix) == 2
            and all(isinstance(row, list) and len(row) == 2 for row in matrix)
            and all(type(value) is int and value >= 0 for row in matrix for value in row)
            and sum(sum(row) for row in matrix) == expected_count,
            "Invalid confusion matrix.")
    metrics = partition.get("metrics", {})
    require(set(metrics) == set(METRICS)
            and all(type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1
                    for value in metrics.values()), "Invalid evaluation metrics.")


def validate_reports(payloads, manifest):
    metadata = json.loads(payloads["model_metadata.json"])
    evaluation = json.loads(payloads["evaluation_report.json"])
    benchmark = read_json(DEFAULT_MANIFEST)
    model_hash = digest(payloads["candidate.joblib"])
    dataset_hash = manifest["dataset_sha256"]
    require(dataset_hash == benchmark["canonical_sha256"], "Non-benchmark dataset fingerprint.")
    require(model_hash == manifest["model_sha256"] == metadata.get("model_sha256") == evaluation.get("model_sha256"),
            "Model hash mismatch across candidate and reports.")
    require(metadata.get("dataset_sha256") == evaluation.get("dataset_sha256") == dataset_hash,
            "Dataset hash mismatch across reports.")
    require(metadata.get("experiment") == FROZEN_CONFIG
            and evaluation.get("experiment_id") == FROZEN_CONFIG["experiment_id"]
            and evaluation.get("threshold") == FROZEN_CONFIG["threshold"],
            "Candidate does not match the frozen experiment.")
    require(metadata.get("features") == FEATURES and metadata.get("target_map") == TARGET_MAP
            and evaluation.get("label_order") == ["Certified", "Denied"],
            "Feature/target contract mismatch.")
    require(metadata.get("trained_rows") == benchmark["counts"]["train"], "Training row count mismatch.")
    versions = metadata.get("versions", {})
    require(all(isinstance(versions.get(name), str) and versions[name]
                for name in ("python", "scikit_learn", "numpy", "pandas", "joblib")),
            "Missing runtime version metadata.")
    require(metadata.get("promotion_status") == evaluation.get("promotion_status") == "not_promoted",
            "Unexpected source promotion status.")
    verify_partition(evaluation.get("validation"), benchmark["counts"]["validation"])
    verify_partition(evaluation.get("holdout"), benchmark["counts"]["test"])
    return metadata, evaluation


def verify_bytes(data, descriptor):
    require(len(data) == descriptor["size_bytes"] and digest(data) == descriptor["sha256"],
            "Registry artifact hash or size mismatch.")


def prepare_candidate(run_dir):
    run = Path(run_dir)
    require(RUN.fullmatch(run.name) is not None, "Use a completed experiment run directory.")
    summary = read_json(run / "run_summary.json")
    require(summary.get("status") == "completed" and summary.get("holdout_evaluated") is True
            and summary.get("promotion_status") == "not_promoted",
            "Register only a completed, evaluated local candidate.")
    # Resolve known relative paths, never paths supplied by the run summary.
    payloads = {name: read_limited(run / relative) for name, relative in FILES.items()}
    manifest = {
        "registry_format": 1,
        "run_id": run.name,
        "dataset_sha256": summary["dataset_sha256"],
        "model_sha256": summary["model_sha256"],
        "files": {name: {"sha256": digest(data), "size_bytes": len(data)} for name, data in payloads.items()},
    }
    validate_reports(payloads, manifest)
    return digest(canonical_json(manifest)), manifest, payloads


def parse_manifest(raw, version):
    require(is_hash(version), "Expected a full 64-character registry version.")
    require(digest(raw) == version, "Manifest identity mismatch.")
    manifest = json.loads(raw)
    require(canonical_json(manifest) == raw, "Manifest is not in canonical form.")
    require(manifest.get("registry_format") == 1
            and is_hash(manifest.get("dataset_sha256")) and is_hash(manifest.get("model_sha256"))
            and set(manifest.get("files", {})) == set(FILES),
            "Unsupported registry manifest.")
    for descriptor in manifest["files"].values():
        require(is_hash(descriptor.get("sha256")) and type(descriptor.get("size_bytes")) is int
                and 0 < descriptor["size_bytes"] <= MAX_BYTES, "Invalid registry manifest descriptor.")
    require(manifest["files"]["candidate.joblib"]["sha256"] == manifest["model_sha256"],
            "Manifest candidate hash mismatch.")
    return manifest


class ModelRegistry:
    def __init__(self, store, cache_dir="artifact/model_cache"):
        self.store = store
        self.cache_dir = Path(cache_dir)

    def _put_immutable(self, key, data):
        try:
            self.store.put(key, data)
        except RegistryConflict:
            existing, _ = self.store.get(key)
            require(existing == data, "Existing immutable registry object differs.")

    def register(self, run_dir):
        version, manifest, payloads = prepare_candidate(run_dir)
        # Manifest last: a partially uploaded version is never considered complete.
        for name, data in payloads.items():
            self._put_immutable(version_key(version, name), data)
        self._put_immutable(version_key(version, "manifest.json"), canonical_json(manifest))
        self.verify(version)
        return version

    def manifest(self, version):
        raw, _ = self.store.get(version_key(version, "manifest.json"))
        return parse_manifest(raw, version)

    def verify(self, version):
        manifest = self.manifest(version)
        payloads = {}
        for name, descriptor in manifest["files"].items():
            data, _ = self.store.get(version_key(version, name))
            verify_bytes(data, descriptor)
            payloads[name] = data
        metadata, evaluation = validate_reports(payloads, manifest)
        return {"version": version, "model_sha256": manifest["model_sha256"], "dataset_sha256": manifest["dataset_sha256"],
                "versions": metadata["versions"], "holdout_metrics": evaluation["holdout"]["metrics"]}

    def fetch(self, version):
        """Cache a pinned version; verify every file before returning a path."""
        manifest = self.manifest(version)
        target = self.cache_dir / version
        payloads = {}
        hits = 0
        for name, descriptor in manifest["files"].items():
            path = target / name
            try:
                data = read_limited(path)
                verify_bytes(data, descriptor)
                hits += 1
            except (FileNotFoundError, ValueError):
                data, _ = self.store.get(version_key(version, name))
                verify_bytes(data, descriptor)
                atomic_write(path, data)
            payloads[name] = data
        validate_reports(payloads, manifest)
        atomic_write(target / "manifest.json", canonical_json(manifest))
        return target, hits

    def _pointer(self):
        try:
            raw, etag = self.store.get(POINTER_KEY)
        except ObjectMissing:
            return {"version": None, "previous_version": None}, None
        value = json.loads(raw)
        require(value.get("registry_format") == 1 and "version" in value and "previous_version" in value
                and all(item is None or is_hash(item) for item in (value["version"], value["previous_version"])),
                "Invalid benchmark pointer.")
        return value, etag

    def status(self):
        value, _ = self._pointer()
        return value

    def _switch(self, pointer, etag, version, action):
        if version is not None:
            self.verify(version)
        value = {
            "registry_format": 1, "version": version,
            "previous_version": pointer["version"], "action": action,
            "changed_at": datetime.now(timezone.utc).isoformat(), "change_id": uuid4().hex,
        }
        self.store.put(POINTER_KEY, canonical_json(value), expected_etag=etag)
        return value

    def promote(self, version, expected_current):
        require(is_hash(version), "Invalid candidate version.")
        pointer, etag = self._pointer()
        if pointer["version"] != expected_current:
            raise RegistryConflict("Active benchmark version differs from expected current.")
        require(version != pointer["version"], "Candidate is already active.")
        return self._switch(pointer, etag, version, "promote")

    def rollback(self, expected_current):
        pointer, etag = self._pointer()
        if pointer["version"] != expected_current:
            raise RegistryConflict("Active benchmark version differs from expected current.")
        require(etag is not None and pointer["version"] is not None, "No active benchmark to roll back.")
        return self._switch(pointer, etag, pointer["previous_version"], "rollback")
