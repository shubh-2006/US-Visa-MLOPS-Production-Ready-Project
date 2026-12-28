"""Registry tests use temporary directories and a fake S3 client, not AWS."""

import io
from pathlib import Path
import tempfile
import unittest

from us_visa.components.data_transformation import FEATURES, TARGET_MAP
from us_visa.components.model_trainer import FROZEN_CONFIG
from us_visa.registry.model_registry import (
    ModelRegistry, METRICS, POINTER_KEY, canonical_json, digest, prepare_candidate, version_key,
)
from us_visa.registry.storage import LocalStore, S3Store, ObjectMissing, RegistryConflict
from us_visa.utils.dataset_contract import DEFAULT_MANIFEST, read_json, write_json


def make_run(root, name="20261227_120616_63be6315", model=b"trusted-model-fixture"):
    run = Path(root) / name
    trainer = run / "model_trainer"
    trainer.mkdir(parents=True)
    (trainer / "candidate.joblib").write_bytes(model)
    benchmark = read_json(DEFAULT_MANIFEST)
    fingerprint = benchmark["canonical_sha256"]
    model_hash = digest(model)
    metadata = {
        "experiment": FROZEN_CONFIG, "dataset_sha256": fingerprint, "model_sha256": model_hash,
        "trained_rows": benchmark["counts"]["train"], "features": FEATURES, "target_map": TARGET_MAP,
        "versions": dict.fromkeys(("python", "scikit_learn", "numpy", "pandas", "joblib"), "test"),
        "promotion_status": "not_promoted",
    }
    partition = {"n": benchmark["counts"]["test"], "metrics": dict.fromkeys(METRICS, .5),
                 "confusion_matrix": [[2500, 900], [700, 996]]}
    report = {
        "dataset_sha256": fingerprint, "model_sha256": model_hash,
        "experiment_id": FROZEN_CONFIG["experiment_id"], "threshold": .4,
        "label_order": ["Certified", "Denied"], "validation": partition, "holdout": partition,
        "promotion_status": "not_promoted",
    }
    write_json(trainer / "model_metadata.json", metadata)
    write_json(run / "model_evaluation/evaluation_report.json", report)
    write_json(run / "run_summary.json", {
        "status": "completed", "holdout_evaluated": True, "promotion_status": "not_promoted",
        "dataset_sha256": fingerprint, "model_sha256": model_hash,
    })
    return run


class FakeAwsError(Exception):
    def __init__(self, code):
        self.response = {"Error": {"Code": code}}


class FakeS3:
    def __init__(self):
        self.objects = {}
        self.writes = []
        self.reads = []

    def get_object(self, Bucket, Key):
        self.reads.append(Key)
        if Key not in self.objects:
            raise FakeAwsError("NoSuchKey")
        data = self.objects[Key]
        return {"Body": io.BytesIO(data), "ETag": '"' + digest(data) + '"', "ContentLength": len(data)}

    def put_object(self, Bucket, Key, Body, ContentType, **conditions):
        self.writes.append((Key, conditions))
        if "IfNoneMatch" in conditions:
            if Key in self.objects:
                raise FakeAwsError("PreconditionFailed")
        elif "IfMatch" in conditions:
            if Key not in self.objects or conditions["IfMatch"] != '"' + digest(self.objects[Key]) + '"':
                raise FakeAwsError("PreconditionFailed")
        else:
            raise AssertionError("Unconditional write")
        self.objects[Key] = Body


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.run = make_run(self.root)
        self.store = LocalStore(self.root / "registry")
        self.registry = ModelRegistry(self.store, self.root / "cache")

    def tearDown(self):
        self.tmp.cleanup()

    def test_register_verify_idempotent_without_promotion(self):
        version = self.registry.register(self.run)
        self.assertEqual(self.registry.register(self.run), version)
        self.assertEqual(self.registry.verify(version)["version"], version)
        self.assertIsNone(self.registry.status()["version"])

    def test_incomplete_or_tampered_run_rejected(self):
        path = self.run / "model_trainer/candidate.joblib"
        path.write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "Model hash mismatch"):
            self.registry.register(self.run)
        path.write_bytes(b"trusted-model-fixture")
        report_path = self.run / "model_evaluation/evaluation_report.json"
        report = read_json(report_path)
        report["holdout"] = None
        write_json(report_path, report)
        with self.assertRaisesRegex(ValueError, "complete frozen"):
            self.registry.register(self.run)
        self.assertFalse((self.root / "registry").exists())

    def test_partial_version_not_visible(self):
        version, manifest, payloads = prepare_candidate(self.run)
        self.store.put(version_key(version, "candidate.joblib"), payloads["candidate.joblib"])
        with self.assertRaises(ObjectMissing):
            self.registry.verify(version)
        # Resuming the same upload is safe, and manifest appears last.
        self.assertEqual(self.registry.register(self.run), version)

    def test_remote_tampering_rejected(self):
        version = self.registry.register(self.run)
        obj = self.store._path(version_key(version, "candidate.joblib"))
        obj.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "hash or size"):
            self.registry.verify(version)
        with self.assertRaises(ValueError):
            self.registry.promote(version, None)
        self.assertIsNone(self.registry.status()["version"])

    def test_manifest_tampering_and_path_traversal_rejected(self):
        version = self.registry.register(self.run)
        self.store._path(version_key(version, "manifest.json")).write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "Manifest identity"):
            self.registry.verify(version)
        with self.assertRaises(ValueError):
            self.registry.verify("../model.pkl")
        with self.assertRaises(ValueError):
            self.store.put("model.pkl", b"forbidden")

    def test_promote_and_rollback_require_expected_current(self):
        first = self.registry.register(self.run)
        second = self.registry.register(make_run(self.root, "20261227_120617_63be6316", b"another-model"))
        self.registry.promote(first, None)
        with self.assertRaises(RegistryConflict):
            self.registry.promote(second, None)
        self.registry.promote(second, first)
        self.assertEqual(self.registry.status()["version"], second)
        self.assertEqual(self.registry.rollback(second)["version"], first)
        with self.assertRaises(RegistryConflict):
            self.registry.rollback(second)

    def test_initial_promotion_can_be_deactivated(self):
        version = self.registry.register(self.run)
        self.registry.promote(version, None)
        self.assertIsNone(self.registry.rollback(version)["version"])

    def test_local_conditional_write_rejects_stale_etag(self):
        self.store.put(POINTER_KEY, b"first")
        _, old = self.store.get(POINTER_KEY)
        self.store.put(POINTER_KEY, b"new", expected_etag=old)
        with self.assertRaises(RegistryConflict):
            self.store.put(POINTER_KEY, b"stale", expected_etag=old)

    def test_s3_adapter_and_verified_cache(self):
        s3 = FakeS3()
        s3.objects["model.pkl"] = b"legacy"
        registry = ModelRegistry(S3Store("private-bucket", "us-east-1", client=s3), self.root / "s3-cache")
        version = registry.register(self.run)
        self.assertEqual(s3.writes[3][0], version_key(version, "manifest.json"))
        self.assertTrue(all(condition == {"IfNoneMatch": "*"} for _, condition in s3.writes))
        self.assertEqual(registry.register(self.run), version)
        target, hits = registry.fetch(version)
        self.assertEqual(hits, 0)
        s3.reads.clear()
        self.assertEqual(registry.fetch(version)[1], 3)
        self.assertEqual(s3.reads, [version_key(version, "manifest.json")])
        (target / "candidate.joblib").write_bytes(b"broken")
        self.assertEqual(registry.fetch(version)[1], 2)
        self.assertEqual((target / "candidate.joblib").read_bytes(), b"trusted-model-fixture")
        registry.promote(version, None)
        registry.rollback(version)
        self.assertIn("IfMatch", s3.writes[-1][1])
        self.assertEqual(s3.objects["model.pkl"], b"legacy")
        self.assertTrue(all(key.startswith("model-registry/v1/") for key, _ in s3.writes))

    def test_access_denied_is_not_missing(self):
        class Denied(FakeS3):
            def get_object(self, **kwargs):
                raise FakeAwsError("AccessDenied")

        with self.assertRaises(FakeAwsError):
            ModelRegistry(S3Store("bucket", "region", client=Denied())).status()


if __name__ == "__main__":
    unittest.main()
