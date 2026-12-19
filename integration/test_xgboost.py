"""Actual XGBoost CPU integration tests on artificial grouped data."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from src.demo import BASE, SEED, evaluate, load

class XGBoostIntegration(unittest.TestCase):
    def test_cli_workflow_repeatable(self) -> None:
        """Exercise the public workflow twice and validate all XGB metrics."""
        sample = BASE / "data" / "synthetic.csv"
        first = evaluate(sample, True)
        second = evaluate(sample, True)
        self.assertEqual(first, second)
        self.assertFalse(set(first["train_groups"]) & set(first["test_groups"]))
        self.assertEqual(first["train_rows"] + first["test_rows"], 288)
        self.assertEqual(set(first["metrics"]["xgboost"]), {"accuracy", "f1", "roc_auc"})
        self.assertTrue(all(0 <= v <= 1 for v in first["metrics"]["xgboost"].values()))

    def test_probability_and_round_trip(self) -> None:
        """Verify bounded probabilities, model reload and held-out preprocessing."""
        x, y, g = load(BASE / "data" / "synthetic.csv")
        train, test = next(GroupShuffleSplit(n_splits=1, test_size=.25,
                           random_state=SEED).split(x, y, g))
        self.assertFalse(set(g[train]) & set(g[test]))
        scaler = StandardScaler().fit(x[train])
        a, b = scaler.transform(x[train]), scaler.transform(x[test])
        model = XGBClassifier(n_estimators=80, max_depth=3, random_state=SEED, n_jobs=1)
        model.fit(a, y[train])
        prob = model.predict_proba(b)
        self.assertEqual(prob.shape, (len(test), 2))
        self.assertTrue(np.isfinite(prob).all())
        self.assertTrue(((prob >= 0) & (prob <= 1)).all())
        np.testing.assert_allclose(prob.sum(axis=1), 1, atol=1e-6)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            model.save_model(path)
            restored = XGBClassifier()
            restored.load_model(path)
            np.testing.assert_allclose(restored.predict_proba(b), prob, atol=1e-7)

    def test_invalid_data_fails(self) -> None:
        """Ensure invalid input fails before training."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.csv"
            path.write_text("group,slope_deg,rain_mm,ndvi,wetness,label\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                evaluate(path, True)
