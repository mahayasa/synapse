"""Augmentation runner and SMOTE baseline on constructed cases (offline)."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent / "agent"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402,F401  agent/ and benchmark/ on the path
from backends import get_backend  # noqa: E402
from backends.smote_backend import smote  # noqa: E402
from harness.augmentation import ece, run_augmentation, summarize, to_markdown  # noqa: E402
from test_subgroups import patients  # noqa: E402


class SmoteTests(unittest.TestCase):
    def setUp(self):
        self.df = patients(600, 1).drop(columns=["patient_id"])

    def test_class_mix_and_targeted_classes(self):
        s = smote(self.df, "diabetes", 400, seed=0)
        self.assertEqual(len(s), 400)
        self.assertAlmostEqual(s["diabetes"].mean(), self.df["diabetes"].mean(), delta=0.02)
        only_pos = smote(self.df, "diabetes", {1: 50}, seed=0)
        self.assertEqual(set(only_pos["diabetes"]), {1})

    def test_values_stay_in_range_and_types(self):
        s = smote(self.df, "diabetes", 400, seed=0)
        for c in ("age", "bmi", "glucose"):
            self.assertGreaterEqual(s[c].min(), self.df[c].min())
            self.assertLessEqual(s[c].max(), self.df[c].max())
        self.assertTrue(set(s["sex"]) <= {"F", "M"})
        self.assertTrue(set(s["ethnicity"]) <= {"A", "B", "C"})
        self.assertTrue(np.allclose(s["bmi"], s["bmi"].round(2)))      # source precision kept

    def test_deterministic(self):
        pd.testing.assert_frame_equal(smote(self.df, "diabetes", 100, seed=3), smote(self.df, "diabetes", 100, seed=3))

    def test_backend_writes_tables_with_fresh_ids(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "real"
            src.mkdir()
            patients(300, 1).to_csv(src / "patients.csv", index=False)
            meta = get_backend({"backend": "smote", "real_data": str(src), "target": "diabetes",
                                "rows": 200, "seed": 1}).generate(Path(d) / "out")
            self.assertEqual(meta["tables"], {"patients": 200})
            out = pd.read_csv(Path(d) / "out" / "patients.csv")
            self.assertTrue(out["patient_id"].astype(str).str.startswith("S").all())


class AugmentationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        real = patients(3000, 1)
        cls.train, cls.hold = real.iloc[:1500], real.iloc[1500:]
        good = patients(3000, 2)
        bad = patients(3000, 3)
        bad["diabetes"] = np.random.default_rng(0).integers(0, 2, len(bad))   # labels are pure noise
        cls.long = run_augmentation(cls.train, cls.hold, {"good": good, "bad": bad}, "diabetes",
                                    fractions=(0.03, 1.0), mixes=(1.0, "balance"), models=("logreg",),
                                    seeds=(0, 1), subgroups=["ethnicity"], exclude=["patient_id"])
        cls.summ = summarize(cls.long)

    def gain(self, source, mix, frac, metric="auroc", group="all"):
        s = self.summ
        row = s[(s.source == source) & (s["mix"] == mix) & (s.fraction == frac) & (s.metric == metric) & (s.group == group)]
        return float(row["gain"].iloc[0])

    def test_grid_complete(self):
        self.assertEqual(set(self.long["source"]), {"real_only", "good", "bad", "smote"})
        self.assertEqual(set(self.long["metric"]), {"auroc", "auprc", "brier", "ece"})
        self.assertIn("ethnicity=A", set(self.long["group"]))
        self.assertNotIn("fit_error", set(self.long["metric"]))

    def test_good_synthetic_helps_with_little_real_data(self):
        self.assertGreater(self.gain("good", "1.0", 0.03, "auprc"), 0.0)
        self.assertGreater(self.gain("good", "1.0", 0.03), self.gain("bad", "1.0", 0.03))

    def test_noise_labels_hurt(self):
        # A linear model keeps its ranking (random labels add no direction), but its
        # probabilities are pulled toward 50%: the damage shows up in calibration.
        self.assertLess(self.gain("bad", "1.0", 1.0), 0.0)
        self.assertLess(self.gain("bad", "1.0", 1.0, "ece"), -0.05)
        self.assertLess(self.gain("bad", "1.0", 1.0, "brier"), -0.02)

    def test_real_only_gain_is_zero_and_report_renders(self):
        r = self.summ[self.summ.source == "real_only"]
        self.assertTrue(np.allclose(r["gain"], 0))
        md = to_markdown(self.summ, "auroc")
        self.assertIn("| good | 1.0 |", md)
        self.assertIn("Real-only auroc", md)

    def test_ece(self):
        y = np.array([0, 0, 1, 1] * 50)
        self.assertAlmostEqual(ece(y, y.astype(float)), 0.0)
        self.assertAlmostEqual(ece(y, np.full(len(y), 0.9)), 0.4, places=6)

    def test_regression_target(self):
        long = run_augmentation(self.train, self.hold, {"good": patients(1500, 2)}, "glucose",
                                fractions=(0.1,), mixes=(1.0,), models=("hgb",), seeds=(0,),
                                exclude=["patient_id"])
        self.assertEqual(set(long["metric"]), {"r2", "mae"})


if __name__ == "__main__":
    unittest.main()
