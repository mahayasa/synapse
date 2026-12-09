"""Subgroup metrics on constructed cases where the right answer is known (offline)."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent / "agent"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402,F401  agent/ and benchmark/ on the path
from evaluation import compare, evaluate_dataset, to_markdown  # noqa: E402
from evaluation import subgroups as SG  # noqa: E402

UTIL = {"table": "patients", "target": "diabetes", "task": "classification"}


def patients(n, seed, eth_p=(0.70, 0.25, 0.05)):
    rng = np.random.default_rng(seed)
    eth = rng.choice(["A", "B", "C"], n, p=list(eth_p))
    sex = rng.choice(["F", "M"], n)
    age = rng.normal(55, 12, n).clip(18, 90).round(1)
    bmi = (24 + 0.08 * (age - 55) + 2.0 * (eth == "C") + rng.normal(0, 4, n)).round(2)
    glucose = (85 + 1.0 * bmi + 0.3 * (age - 55) + rng.normal(0, 12, n)).round(1)
    return pd.DataFrame({"patient_id": np.arange(n), "ethnicity": eth, "sex": sex, "age": age,
                         "bmi": bmi, "glucose": glucose,
                         "diabetes": (glucose + rng.normal(0, 6, n) > 125).astype(int)})


class SubgroupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.real = patients(6000, 1)
        fair = patients(6000, 2)
        rng = np.random.default_rng(7)
        distorted = fair.copy()
        b = distorted["ethnicity"] == "B"
        distorted.loc[b, "glucose"] = rng.normal(110, 30, b.sum()).round(1)      # B's relationships lost
        distorted.loc[b, "diabetes"] = rng.integers(0, 2, b.sum())
        cls.cases = {
            "fair": fair,
            "erased": fair[fair["ethnicity"] != "C"].reset_index(drop=True),
            "shrunk": patients(6000, 3, eth_p=(0.79, 0.20, 0.01)),
            "distorted": distorted,
        }
        cls.rep = {k: SG.subgroup_report(cls.real, s, {"column": "ethnicity"}, utility_cfg=UTIL)
                   for k, s in cls.cases.items()}

    def test_fair_data_scores_high(self):
        r = self.rep["fair"]
        self.assertGreater(r["representation"], 0.97)
        self.assertEqual(r["erased_groups"], [])
        self.assertGreater(r["score"], 0.85)
        self.assertLess(r["utility"]["gap_added_by_synthetic"], 0.1)

    def test_erased_group_fails(self):
        r = self.rep["erased"]
        self.assertEqual(r["erased_groups"], ["C"])
        self.assertEqual(r["score"], 0.0)
        self.assertEqual(r["groups"]["C"]["synthetic_rows"], 0)

    def test_shrunk_minority_lowers_representation(self):
        r = self.rep["shrunk"]
        self.assertEqual(r["erased_groups"], [])
        self.assertLess(r["representation"], self.rep["fair"]["representation"] - 0.05)
        self.assertAlmostEqual(r["groups"]["C"]["synthetic_share"], 0.01, delta=0.005)

    def test_distorted_group_is_the_worst(self):
        r, f = self.rep["distorted"], self.rep["fair"]
        self.assertEqual(r["fidelity_worst_group"], "B")
        self.assertLess(r["fidelity_worst"], f["fidelity_worst"] - 0.05)
        self.assertEqual(r["utility"]["worst_group"], "B")
        self.assertLess(r["utility"]["worst_ratio"], 0.6)
        self.assertGreater(r["utility"]["gap_added_by_synthetic"], 0.2)
        self.assertLess(r["score"], f["score"] - 0.2)
        self.assertGreater(r["representation"], 0.97)    # shares are fine; the damage is inside the group

    def test_numeric_column_is_banded(self):
        r = SG.subgroup_report(self.real, self.cases["fair"], {"column": "age", "bins": 4})
        self.assertEqual(len(r["groups"]), 4)
        for g in r["groups"].values():
            self.assertAlmostEqual(g["real_share"], 0.25, delta=0.01)
        self.assertGreater(r["representation"], 0.95)

    def test_spec_parsing(self):
        self.assertEqual(SG.parse_spec(["sex", "age:5", {"column": "bmi"}]),
                         [{"column": "sex", "bins": 4}, {"column": "age", "bins": 5}, {"column": "bmi", "bins": 4}])

    def test_small_groups_not_scored(self):
        real = patients(6000, 4, eth_p=(0.897, 0.1, 0.003))   # about 18 real C rows, ~5 in the test split
        r = SG.subgroup_report(real, self.cases["fair"], {"column": "ethnicity"}, utility_cfg=UTIL)
        self.assertLess(r["groups"]["C"]["real_rows"], 30)
        self.assertNotIn("fidelity", r["groups"]["C"])
        self.assertNotIn("utility", r["groups"]["C"])
        self.assertIn("fidelity", r["groups"]["B"])


class ReportIntegrationTests(unittest.TestCase):
    def test_evaluator_reports_subgroups(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real, fair = patients(3000, 1), patients(3000, 2)
            for k, df in {"real": real, "fair": fair, "erased": fair[fair["ethnicity"] != "C"]}.items():
                (root / k).mkdir()
                df.to_csv(root / k / "patients.csv", index=False)
            cfg = {"seed": 0, "utility": UTIL, "subgroups": ["ethnicity", "sex", "age:4", "not_a_column"]}
            reps = {k: evaluate_dataset(root / "real", root / k, cfg) for k in ("fair", "erased")}
            self.assertEqual(set(reps["fair"]["tables"]["patients"]["subgroups"]), {"ethnicity", "sex", "age"})
            self.assertGreater(reps["fair"]["subgroups"], 0.8)
            self.assertEqual(reps["erased"]["subgroups"], 0.0)
            self.assertTrue(any("missing from the synthetic data: C" in n for n in reps["erased"]["notes"]))
            self.assertTrue(any("not_a_column" in n for n in reps["fair"]["notes"]))
            md = to_markdown(reps["erased"])
            self.assertIn("subgroups: ethnicity", md)
            self.assertIn("**missing: C**", md)
            self.assertIn("subgroups", compare(reps).splitlines()[0])


if __name__ == "__main__":
    unittest.main()
