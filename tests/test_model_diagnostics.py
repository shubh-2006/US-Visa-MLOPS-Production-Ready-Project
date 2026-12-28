import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from test_data_contract import fixture
from us_visa.components.data_transformation import FEATURES
from us_visa.experiments.diagnostics import (
    bootstrap_intervals, calibration_summary, discrimination_curves,
    distribution_stress, labels, metrics, permutation_diagnostics,
    run_diagnostics, subgroup_uncertainty, threshold_diagnostics, verify_evaluation,
    wilson_interval,
)


class WageModel:
    classes_ = np.array([0, 1])

    def __init__(self, frame):
        self.valid_pairs = set(zip(frame["prevailing_wage"], frame["unit_of_wage"]))

    def predict_proba(self, frame):
        if not set(zip(frame["prevailing_wage"], frame["unit_of_wage"])) <= self.valid_pairs:
            raise AssertionError("Wage units and amounts became inconsistent")
        scores = np.where(frame["unit_of_wage"] == "Hour", .7, .2)
        return np.column_stack([1 - scores, scores])


class DiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.frame = fixture()
        self.frame.loc[:9, "unit_of_wage"] = "Hour"
        self.frame.loc[:9, "prevailing_wage"] = np.arange(10) + 20.
        self.frame.loc[:5, "education_of_employee"] = "High School"
        self.frame.loc[:2, "continent"] = "Oceania"
        self.y = labels(self.frame)
        self.model = WageModel(self.frame)
        self.scores = self.model.predict_proba(self.frame[FEATURES])[:, 1]
        self.threshold = .4

    def test_registered_metric_reproduction_and_mismatch(self):
        expected = metrics(self.y, self.scores, self.threshold)
        expected["pr_auc"] = expected.pop("average_precision")
        stored = {"n": len(self.y), "metrics": expected,
                  "confusion_matrix": confusion_matrix(self.y, self.scores >= self.threshold, labels=[0, 1]).tolist()}
        verify_evaluation(self.y, self.scores, self.threshold, stored)
        stored["metrics"]["accuracy"] += .01
        with self.assertRaisesRegex(ValueError, "mismatch"):
            verify_evaluation(self.y, self.scores, self.threshold, stored)

    def test_fingerprint_mismatch_rejected_before_scoring(self):
        service = SimpleNamespace(metadata={"dataset_sha256": "expected"})
        with self.assertRaisesRegex(ValueError, "snapshot"):
            run_diagnostics(service, {}, "changed")

    def test_bootstrap_is_deterministic(self):
        a = bootstrap_intervals(self.y, self.scores, self.threshold, 30, 42)
        b = bootstrap_intervals(self.y, self.scores, self.threshold, 30, 42)
        self.assertEqual(a, b)
        for v in a["metrics"].values():
            self.assertLessEqual(v["lower"], v["upper"])
        self.assertEqual(a["valid_replicates"], 30)

    def test_group_support_and_intervals(self):
        rows = {r["continent"]: r for r in subgroup_uncertainty(self.frame, self.scores, self.threshold, 5)}
        self.assertIsNone(rows["Oceania"]["denied_recall"])
        self.assertIsNone(rows["Oceania"]["false_denied_rate"])
        a = rows["Asia"]["denied_recall"]
        self.assertEqual(a["denominator"], rows["Asia"]["denied_n"])
        self.assertLessEqual(a["lower"], a["estimate"])
        self.assertGreaterEqual(a["upper"], a["estimate"])
        self.assertIsNone(wilson_interval(0, 0))

    def test_calibration_and_curves(self):
        result = calibration_summary(np.array([0, 0, 1, 1]), np.array([0., .2, .8, 1.]))
        self.assertEqual(sum(r["n"] for r in result["bins"]), 4)
        self.assertEqual(result["bins"][-1]["n"], 1)
        self.assertAlmostEqual(result["ece"], .1)
        curves = discrimination_curves(self.y, self.scores)
        self.assertEqual(curves["roc"][0], {"x": 0., "y": 0.})
        self.assertEqual(curves["roc"][-1], {"x": 1., "y": 1.})
        threshold = threshold_diagnostics(self.y, self.scores, .41)
        self.assertIn(.41, [r["threshold"] for r in threshold["points"]])

    def test_permutations_preserve_wage_pair_and_source(self):
        original = self.frame.copy(deep=True)
        kwargs = dict(repeats=2, seed=41, progress=lambda _: None)
        a = permutation_diagnostics(self.model, self.frame, self.y, self.scores, self.threshold, **kwargs)
        b = permutation_diagnostics(self.model, self.frame, self.y, self.scores, self.threshold, **kwargs)
        self.assertEqual(a, b)
        self.assertEqual(len(a["features"]), len(FEATURES))
        names = {r["feature"] for r in a["features"]}
        self.assertIn("wage_amount_within_unit", names)
        self.assertIn("wage_amount_and_unit", names)
        self.assertNotIn("continent", names)
        pd.testing.assert_frame_equal(self.frame, original)

    def test_stress_preserves_baseline_and_target_prevalences(self):
        scenarios = {r["scenario"]: r for r in distribution_stress(self.frame, self.y, self.scores, self.threshold)["scenarios"]}
        baseline = metrics(self.y, self.scores, self.threshold)
        for name, value in baseline.items():
            self.assertAlmostEqual(scenarios["observed_validation"]["metrics"][name], value)
        self.assertAlmostEqual(scenarios["denied_prevalence_20"]["weighted_denied_prevalence"], .2)
        self.assertAlmostEqual(scenarios["denied_prevalence_45"]["weighted_denied_prevalence"], .45)
        for row in scenarios.values():
            self.assertLessEqual(row["effective_sample_size"], len(self.y) + 1e-9)


if __name__ == "__main__":
    unittest.main()
