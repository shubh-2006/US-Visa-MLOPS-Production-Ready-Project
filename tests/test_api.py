"""Run API lifecycle, validation and trusted-artifact tests without AWS or httpx."""

import asyncio
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
from us_visa.api.config import Settings
from us_visa.api.main import create_app
from us_visa.api.model_service import StartupError, load_model_service, runtime_versions
from us_visa.components.data_transformation import FEATURES, TARGET_MAP
from us_visa.components.model_trainer import FROZEN_CONFIG, make_candidate
from us_visa.registry.model_registry import ModelRegistry
from us_visa.registry.storage import LocalStore
from us_visa.utils.dataset_contract import DEFAULT_MANIFEST, read_json, write_json
from scripts.check_api import SCENARIO
from test_model_registry import make_run
from test_training_contract import fixture


async def request(app, path, method="GET", data=None):
    payload = json.dumps(data).encode() if data is not None else b""
    messages = []
    sent = False

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": payload, "more_body": False}
        await asyncio.Future()

    async def send(message):
        messages.append(message)

    await app({
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
        "method": method, "scheme": "http", "path": path, "raw_path": path.encode(),
        "root_path": "", "query_string": b"",
        "headers": [(b"host", b"test"), (b"content-type", b"application/json")],
        "client": ("127.0.0.1", 50000), "server": ("test", 80),
    }, receive, send)
    status = next(item["status"] for item in messages if item["type"] == "http.response.start")
    body = b"".join(item.get("body", b"") for item in messages if item["type"] == "http.response.body")
    return status, json.loads(body)


def build_cached_candidate(root, expected_versions=None):
    frame = fixture()
    model = make_candidate(FROZEN_CONFIG)
    model.fit(frame[FEATURES], frame["case_status"].map(TARGET_MAP))
    fingerprint = read_json(DEFAULT_MANIFEST)["canonical_sha256"]
    file = io.BytesIO()
    joblib.dump({"format_version": 1, "model": model, "threshold": .4, "features": FEATURES,
                 "target_map": TARGET_MAP, "dataset_sha256": fingerprint}, file)
    run = make_run(root, model=file.getvalue())
    metadata_path = run / "model_trainer/model_metadata.json"
    metadata = read_json(metadata_path)
    metadata["versions"] = expected_versions or runtime_versions()
    write_json(metadata_path, metadata)
    report_path = run / "model_evaluation/evaluation_report.json"
    report = read_json(report_path)
    for name in ("validation", "holdout"):
        report[name]["subgroup_audit"] = []
        report[name]["minimum_class_support_for_audit"] = 20
    write_json(report_path, report)
    registry = ModelRegistry(LocalStore(root / "registry"), root / "cache")
    version = registry.register(run)
    registry.fetch(version)
    return Settings(model_version=version, cache_dir=root / "cache")


class APITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.settings = build_cached_candidate(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_load_verified_model_and_predict(self):
        service = load_model_service(self.settings)
        result = service.predict(SCENARIO)
        self.assertAlmostEqual(sum(result["probabilities"].values()), 1)
        self.assertEqual(result["model_version"], self.settings.model_version)
        self.assertEqual(result["classification_threshold"], .4)

    def test_tampered_cache_rejected_before_unpickle(self):
        path = self.settings.cache_dir / self.settings.model_version / "candidate.joblib"
        original = path.read_bytes()
        try:
            path.write_bytes(b"tampered")
            with patch("us_visa.api.model_service.joblib.load") as deserialize:
                with self.assertRaisesRegex(StartupError, "integrity"):
                    load_model_service(self.settings)
                deserialize.assert_not_called()
        finally:
            path.write_bytes(original)

    def test_runtime_mismatch_rejected_before_unpickle(self):
        with patch("us_visa.api.model_service.runtime_versions", return_value={**runtime_versions(), "scikit_learn": "0.0"}):
            with patch("us_visa.api.model_service.joblib.load") as deserialize:
                with self.assertRaisesRegex(StartupError, "runtime differs"):
                    load_model_service(self.settings)
                deserialize.assert_not_called()

    def test_api_contract_and_one_load_per_lifespan(self):
        calls = []
        def loader(settings):
            calls.append(settings)
            return load_model_service(settings)
        app = create_app(self.settings, loader)
        async def exercise():
            async with app.router.lifespan_context(app):
                status, health = await request(app, "/health")
                self.assertEqual((status, health["status"]), (200, "ok"))
                status, ready = await request(app, "/ready")
                self.assertEqual((status, ready["status"]), (200, "ready"))
                status, info = await request(app, "/api/model")
                self.assertEqual((status, info["version"]), (200, self.settings.model_version))
                self.assertEqual(info["holdout"]["n"], 5096)
                self.assertEqual(info["training_config"], FROZEN_CONFIG)
                for _ in range(3):
                    status, result = await request(app, "/api/predict", "POST", SCENARIO)
                    self.assertEqual(status, 200)
                    expected = "Denied" if result["probabilities"]["denied"] >= .4 else "Certified"
                    self.assertEqual(result["predicted_historical_label"], expected)
                for bad in ({**SCENARIO, "no_of_employees": -2},
                            {**SCENARIO, "yr_of_estab": "2000"},
                            {**SCENARIO, "prevailing_wage": float("nan")},
                            {**SCENARIO, "prevailing_wage": "500"},
                            {**SCENARIO, "continent": "Asia"},
                            {**SCENARIO, "person_name": "example"},
                            {**SCENARIO, "unit_of_wage": "Day"}):
                    status, error = await request(app, "/api/predict", "POST", bad)
                    self.assertEqual(status, 422, error)
                    self.assertTrue(error["detail"])
                status, _ = await request(app, "/train")
                self.assertEqual(status, 404)
        asyncio.run(exercise())
        self.assertEqual(len(calls), 1)

    def test_unready_model_does_not_break_health(self):
        app = create_app(Settings())
        async def exercise():
            async with app.router.lifespan_context(app):
                self.assertEqual((await request(app, "/health"))[0], 200)
                status, ready = await request(app, "/ready")
                self.assertEqual(status, 503)
                self.assertIn("USVISA_MODEL_VERSION", ready["reason"])
                self.assertEqual((await request(app, "/api/model"))[0], 503)
                self.assertEqual((await request(app, "/api/predict", "POST", SCENARIO))[0], 503)
        asyncio.run(exercise())


if __name__ == "__main__":
    unittest.main()
