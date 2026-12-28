"""Research snapshots are optional, version-bound, read-only aggregate data."""
import asyncio
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from us_visa.api.config import Settings
from us_visa.api.main import create_app
from us_visa.api.model_service import ModelService
from us_visa.api.research import REPORT_DIR, ResearchUnavailable, load_research
from us_visa.components.model_trainer import FROZEN_CONFIG
from test_api import request


def published_service():
    # Stand-in for the verified service: no model deserialization in research tests.
    report = json.loads((REPORT_DIR / "diagnostics_report.json").read_text())
    metadata = {
        "dataset_sha256": report["dataset_sha256"], "model_sha256": report["model_sha256"],
        "experiment": FROZEN_CONFIG, "trained_rows": 15288, "versions": report["versions"],
    }
    evaluation = {"label_order": ["Certified", "Denied"]}
    for name, matrix in (("validation", [[2758, 646], [719, 973]]),
                         ("holdout", [[2751, 653], [735, 957]])):
        evidence = report[name]
        metrics = {k: v for k, v in evidence["metrics"].items() if k != "log_loss"}
        metrics["pr_auc"] = metrics.pop("average_precision")
        groups = []
        for r in evidence["subgroup_uncertainty"]:
            row = {k: r[k] for k in ("continent", "n", "certified_n", "denied_n")}
            for key in ("denied_recall", "false_denied_rate"):
                row[key] = r[key]["estimate"] if r[key] else None
            if r["denied_recall"] and r["false_denied_rate"]:
                tp, fp = r["denied_recall"]["numerator"], r["false_denied_rate"]["numerator"]
                tn, fn = r["certified_n"] - fp, r["denied_n"] - tp
                row["macro_f1"] = (2 * tp / (2 * tp + fp + fn) + 2 * tn / (2 * tn + fp + fn)) / 2
            else:
                row["macro_f1"] = None
            groups.append(row)
        evaluation[name] = {"n": evidence["n"], "metrics": metrics, "confusion_matrix": matrix,
                            "subgroup_audit": groups, "minimum_class_support_for_audit": 20}
    return ModelService(report["model_version"], report["threshold"], None, metadata, evaluation)


class ResearchTests(unittest.TestCase):
    def test_snapshot_matches_verified_metadata(self):
        service = published_service()
        result = load_research(service)
        self.assertEqual(result["model_version"], service.version)
        self.assertEqual(len(result["comparison"]["models"]), 12)
        self.assertEqual(set(result["nested"]["summary"]), {"rf", "frozen_reference", "catboost", "logistic"})
        self.assertEqual(result["diagnostics"]["holdout"]["confidence_intervals"]["valid_replicates"], 1000)
        self.assertNotIn("fold_plan", result["comparison"])
        self.assertNotIn("fold_plan", result["nested"])

    def test_mismatched_model_and_metrics_rejected(self):
        service = published_service()
        service.version = "0" * 64
        with self.assertRaises(ResearchUnavailable):
            load_research(service)
        service = published_service()
        service.evaluation["holdout"]["metrics"]["macro_f1"] += .01
        with self.assertRaises(ResearchUnavailable):
            load_research(service)
        service = published_service()
        service.evaluation["validation"]["subgroup_audit"][0]["denied_recall"] += .01
        with self.assertRaises(ResearchUnavailable):
            load_research(service)

    def test_modified_or_missing_report_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "reports"
            shutil.copytree(REPORT_DIR, directory)
            path = directory / "comparison_report.json"
            path.write_bytes(path.read_bytes() + b" ")
            with self.assertRaises(ResearchUnavailable):
                load_research(published_service(), directory)
            path.unlink()
            with self.assertRaises(ResearchUnavailable):
                load_research(published_service(), directory)

    def test_line_endings_do_not_change_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "reports"
            shutil.copytree(REPORT_DIR, directory)

            for path in directory.glob("*.json"):
               normalized = path.read_bytes().replace(b"\r\n", b"\n")
               path.write_bytes(normalized.replace(b"\n", b"\r\n"))

            self.assertEqual(
               load_research(published_service(), directory)["comparison"]["folds"],
               3,
            )

    def test_research_route_ready_mismatch_and_unready(self):
        for matching in (True, False):
            service = published_service()
            if not matching:
                service.version = "0" * 64
            app = create_app(Settings(), loader=lambda _: service)
            async def exercise():
                async with app.router.lifespan_context(app):
                    self.assertEqual((await request(app, "/ready"))[0], 200)
                    status, payload = await request(app, "/api/research")
                    self.assertEqual(status, 200 if matching else 404)
                    if matching:
                        self.assertEqual(payload["model_version"], service.version)
                    self.assertEqual((await request(app, "/api/model"))[0], 200)
            asyncio.run(exercise())
        app = create_app(Settings())
        async def unready():
            async with app.router.lifespan_context(app):
                self.assertEqual((await request(app, "/api/research"))[0], 503)
        asyncio.run(unready())


if __name__ == "__main__":
    unittest.main()
