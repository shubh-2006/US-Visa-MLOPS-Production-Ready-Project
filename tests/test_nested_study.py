import unittest
from importlib.util import find_spec

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from test_data_contract import fixture
from us_visa.components.data_transformation import FEATURES, TARGET_MAP
from us_visa.experiments.nested_study import (
    Candidate, LOGISTIC_CANDIDATES, CAT_CANDIDATES, ProbabilityCalibrator,
    choose_threshold, role_split, _fit_and_calibrate, _search, _candidate_model,
)


def inputs():
    frame = pd.concat([fixture()] * 6, ignore_index=True)
    frame["prevailing_wage"] += np.arange(len(frame))
    return frame[FEATURES], frame["case_status"].map(TARGET_MAP).to_numpy(dtype=int)


class NestedStudyTests(unittest.TestCase):
    def test_role_boundaries_and_determinism(self):
        X, y = inputs()
        fit, score = next(StratifiedKFold(n_splits=3, shuffle=True, random_state=2).split(X, y))
        roles = role_split(fit, y, 42)
        for i, a in enumerate((*roles, score)):
            self.assertEqual(set(y[a]), {0, 1})
            for b in (*roles, score)[i + 1:]:
                self.assertFalse(set(a) & set(b))
        self.assertEqual(set(np.concatenate(roles)), set(fit))
        for a, b in zip(roles, role_split(fit, y, 42)):
            np.testing.assert_array_equal(a, b)

    def test_calibrators_finite_and_monotonic_for_unseen_scores(self):
        p = np.array([.0, .1, .2, .3, .4, .5, .6, .7, .8, 1.])
        y = np.array([0, 0, 1, 0, 0, 1, 0, 1, 1, 1])
        for method in ("none", "sigmoid", "isotonic"):
            fitter = ProbabilityCalibrator(method).fit(p, y)
            scores = fitter.predict(np.linspace(0., 1., 101))
            self.assertTrue(np.isfinite(scores).all())
            self.assertTrue(((0 <= scores) & (scores <= 1)).all())
            self.assertTrue((np.diff(scores) >= -1e-10).all())

    def test_threshold_uses_macro_f1_and_stable_tie_break(self):
        y = np.array([0, 0, 1, 1])
        p = np.array([.1, .2, .35, .45])
        threshold, f1 = choose_threshold(y, p)
        self.assertEqual(f1, 1.)
        self.assertGreater(threshold, .2)
        self.assertLessEqual(threshold, .35)

    def test_outer_labels_do_not_determine_calibration_or_threshold(self):
        X, y = inputs()
        fit, score = next(StratifiedKFold(n_splits=3, shuffle=True, random_state=2).split(X, y))
        roles = role_split(fit, y, 42)
        candidate = LOGISTIC_CANDIDATES[0]
        args = (X, y, *roles, score, "logistic", candidate, 42, 1)
        a = _fit_and_calibrate(*args)
        changed = y.copy()
        changed[score] = 1 - changed[score]
        b = _fit_and_calibrate(X, changed, *roles, score, "logistic", candidate, 42, 1)
        self.assertEqual(a["selected_calibration"], b["selected_calibration"])
        self.assertEqual(a["selected_threshold"], b["selected_threshold"])
        for left, right in zip(a["calibration_comparison"], b["calibration_comparison"]):
            self.assertEqual(left["selection_brier"], right["selection_brier"])
            self.assertEqual(left["selection_macro_f1"], right["selection_macro_f1"])
        self.assertNotEqual(a["outer_metrics"], b["outer_metrics"])

    def test_search_only_uses_development_rows(self):
        X, y = inputs()
        development, _, selection = role_split(np.arange(len(y)), y, 42)
        inner = list(StratifiedKFold(n_splits=2, shuffle=True, random_state=11).split(X.iloc[development], y[development]))
        candidates = (
            Candidate("small", {"n_estimators": 5, "max_depth": 3}),
            Candidate("larger", {"n_estimators": 8, "max_depth": 5}),
        )
        best, rows = _search(X, y, development, inner, "rf", candidates, 12, 1, lambda _: None, 1)
        mutated = y.copy()
        mutated[selection] = 1 - mutated[selection]
        other, results = _search(X, mutated, development, inner, "rf", candidates, 12, 1, lambda _: None, 1)
        self.assertEqual(best.name, other.name)
        self.assertEqual([r["fold_average_precision"] for r in rows], [r["fold_average_precision"] for r in results])

    @unittest.skipUnless(find_spec("catboost"), "CatBoost is not installed")
    def test_native_catboost_candidate_override(self):
        X, y = inputs()
        candidate = Candidate("small", {"iterations": 8, "depth": 4, "auto_class_weights": "Balanced"})
        model = _candidate_model("catboost", candidate, 42, 1)
        model.fit(X, y)
        self.assertEqual(model.named_steps["model"].get_params()["iterations"], 8)
        np.testing.assert_allclose(model.predict_proba(X).sum(axis=1), 1., atol=1e-6)


if __name__ == "__main__":
    unittest.main()
