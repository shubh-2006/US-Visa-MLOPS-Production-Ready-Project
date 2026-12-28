import tempfile
from importlib.util import find_spec
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from us_visa.components.data_transformation import FEATURES, TARGET_MAP, clean_features
from us_visa.experiments.benchmark import (
    CORE, BOOSTING, PERCENTILE, FeatureRepresentation, build_estimator, load_training,
    metric_values, run_benchmark,
)
from us_visa.utils.dataset_contract import make_manifest, read_schema, write_json
from test_data_contract import fixture


class BenchmarkTests(unittest.TestCase):
    def test_only_frozen_training_rows_are_exposed(self):
        frame = fixture()
        manifest = make_manifest(frame, read_schema(), "fixture")
        with tempfile.TemporaryDirectory() as tmp:
            csv, json = Path(tmp) / "data.csv", Path(tmp) / "manifest.json"
            frame.sample(frac=1, random_state=3).to_csv(csv, index=False)
            write_json(json, manifest)
            X, y, fingerprint = load_training(csv, json)
            expected = frame.set_index("case_id").loc[manifest["splits"]["train"]]
            pd.testing.assert_frame_equal(X, expected[FEATURES].reset_index(drop=True))
            np.testing.assert_array_equal(y, expected["case_status"].map(TARGET_MAP))
            self.assertEqual(fingerprint, manifest["canonical_sha256"])
            # Even an alteration outside training invalidates the source snapshot.
            frame.loc[frame["case_id"] == manifest["splits"]["test"][0], "prevailing_wage"] += 1
            frame.to_csv(csv, index=False)
            with self.assertRaisesRegex(ValueError, "contents differ"):
                load_training(csv, json)

    def test_rank_is_unit_conditioned_and_fit_only(self):
        X = clean_features(fixture().iloc[:6])
        X["unit_of_wage"] = ["Hour", "Hour", "Hour", "Year", "Year", "Year"]
        X["prevailing_wage"] = [10., 20., 20., 100., 200., 300.]
        transform = FeatureRepresentation("rank").fit(X)
        score = X.iloc[[0, 3, 1, 2]].copy()
        score["prevailing_wage"] = [20., 200., 1000., 0.5]
        result = transform.transform(score)
        np.testing.assert_allclose(result[PERCENTILE], [2/3, .5, 1., 0.])
        # Changes to other scoring rows must not change a row's representation.
        np.testing.assert_allclose(transform.transform(score.iloc[[0]])[PERCENTILE], [2/3])
        self.assertNotIn(PERCENTILE, X.columns)
        np.testing.assert_array_equal(transform.unit_wages_["Hour"], [10., 20., 20.])

    def test_log_preserves_missing_employee_count(self):
        X = clean_features(fixture())
        transformed = FeatureRepresentation("log").fit_transform(X)
        self.assertTrue(np.isnan(transformed.iloc[0]["no_of_employees"]))
        np.testing.assert_allclose(transformed["prevailing_wage"], np.log1p(X["prevailing_wage"]))
        np.testing.assert_array_equal(transformed["yr_of_estab"], X["yr_of_estab"])

    def test_estimator_uses_fitted_rank_preprocessing(self):
        X = fixture()[FEATURES]
        y = fixture()["case_status"].map(TARGET_MAP)
        recipe = next(r for r in CORE if r.name == "logistic_balanced_rank")
        model = build_estimator(recipe, 42, 1)
        model.fit(X.iloc[:20], y.iloc[:20])
        fit_wage = model.named_steps["representation"].global_wages_
        np.testing.assert_array_equal(fit_wage, np.sort(X.iloc[:20]["prevailing_wage"]))
        self.assertEqual(model.predict_proba(X.iloc[20:]).shape, (10, 2))

    def test_paired_repeats_and_deterministic_metrics(self):
        frame = fixture()
        recipes = tuple(r for r in CORE if r.name in ("majority", "logistic", "logistic_balanced"))
        args = (frame[FEATURES], frame["case_status"].map(TARGET_MAP), recipes)
        first = run_benchmark(*args, seeds=(42, 101), folds=3, jobs=1, progress=lambda _: None)
        second = run_benchmark(*args, seeds=(42, 101), folds=3, jobs=1, progress=lambda _: None)
        self.assertEqual(first["fold_plan"], second["fold_plan"])
        self.assertEqual(len(first["fold_plan"]), 6)
        for a, b in zip(first["models"], second["models"]):
            self.assertEqual(a["summary"], b["summary"])
            self.assertEqual(len(a["folds"]), 6)
            self.assertEqual(len(a["repeats"]), 2)
            self.assertEqual([(f["seed"], f["fold"]) for f in a["folds"]],
                             [(f["seed"], f["fold"]) for f in first["fold_plan"]])
        majority = next(r for r in first["models"] if r["recipe"]["name"] == "majority")
        self.assertAlmostEqual(majority["summary"]["average_precision"]["mean"], 1/3)
        self.assertEqual(len(first["ablation_contrasts"]), 1)

    def test_probability_metrics_not_hard_labels(self):
        labels = np.array([0, 1, 0, 1])
        scores = np.array([.1, .4, .2, .3])
        metrics = metric_values(labels, scores, .5)
        self.assertEqual(metrics["roc_auc"], 1.)
        self.assertEqual(metrics["average_precision"], 1.)
        self.assertEqual(metrics["denied_recall"], 0.)
        self.assertLess(metrics["macro_f1"], 1.)

    def _check_optional_model(self, family):
        frame = fixture()
        recipe = next(r for r in BOOSTING if r.family == family)
        model = build_estimator(recipe, 42, 1)
        model.fit(frame[FEATURES], frame["case_status"].map(TARGET_MAP))
        scores = model.predict_proba(frame[FEATURES])
        self.assertTrue(np.isfinite(scores).all())
        np.testing.assert_allclose(scores.sum(axis=1), 1., atol=1e-6)

    @unittest.skipUnless(find_spec("xgboost"), "XGBoost is not installed")
    def test_xgboost_recipe(self):
        self._check_optional_model("xgboost")

    @unittest.skipUnless(find_spec("catboost"), "CatBoost is not installed")
    def test_catboost_native_recipe(self):
        self._check_optional_model("catboost")

    def test_identifier_or_audit_feature_rejected(self):
        frame = fixture()
        with self.assertRaisesRegex(ValueError, "exact feature contract"):
            run_benchmark(frame, frame["case_status"].map(TARGET_MAP), CORE[:1])


if __name__ == "__main__":
    unittest.main()
