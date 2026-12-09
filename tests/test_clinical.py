"""Clinical-rule checker on constructed cases (offline)."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent / "agent"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402,F401  agent/ and benchmark/ on the path
from evaluation import clinical as CL  # noqa: E402
from evaluation import compare, evaluate_dataset, to_markdown  # noqa: E402

RULES = ROOT / "rules"


def flat(n, seed):
    rng = np.random.default_rng(seed)
    sex = rng.choice(["F", "M"], n)
    age = rng.integers(21, 80, n)
    preg = np.where(sex == "F", rng.poisson(2, n), 0)
    sbp = rng.normal(125, 15, n).round()
    hba1c = rng.lognormal(np.log(5.6), 0.12, n).round(1)
    return pd.DataFrame({"patient_id": np.arange(n), "age": age, "sex": sex, "pregnancies": preg,
                         "bmi": rng.normal(28, 5, n).clip(15, 60).round(1), "sbp": sbp,
                         "dbp": (sbp * 0.62 + rng.normal(0, 5, n)).round(),
                         "fasting_glucose": (hba1c * 18 + rng.normal(0, 10, n)).round(),
                         "hba1c": hba1c, "outcome": (hba1c >= 6.5).astype(int)})


class ClinicalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = CL.load_rules(RULES / "health_ehr_flat.yaml")
        cls.real = flat(2000, 1)
        cls.good = flat(2000, 2)
        bad = flat(2000, 3)
        idx = bad.index[:150]                                   # 150 rows + 50 more men = 10% broken
        bad.loc[idx[:50], ["sbp", "dbp"]] = bad.loc[idx[:50], ["dbp", "sbp"]].to_numpy()   # swapped
        bad.loc[idx[50:100], "hba1c"] = 48.0                    # IFCC mmol/mol instead of %
        m = bad.index[(bad["sex"] == "M") & (bad.index >= 200)][:50]   # rows not broken above
        bad.loc[m, "pregnancies"] = 3                           # pregnant men
        bad.loc[idx[100:150], "bmi"] = -5.0
        cls.bad = bad

    def test_all_shipped_rule_files_load(self):
        for f in RULES.glob("*.yaml"):
            spec = CL.load_rules(f)
            self.assertTrue(spec["rules"], f.name)
            self.assertIn("status", spec, f.name)

    def test_good_data_passes(self):
        r = CL.clinical_report(self.real, self.good, self.spec)
        self.assertEqual(r["synthetic"]["error_row_rate"], 0.0)
        self.assertEqual(r["score"], 1.0)

    def test_broken_rows_are_found(self):
        r = CL.clinical_report(self.real, self.bad, self.spec)
        rules = r["synthetic"]["rules"]
        self.assertEqual(rules["sbp_above_dbp"]["violations"], 50)
        self.assertEqual(rules["hba1c_range"]["violations"], 50)
        self.assertEqual(rules["male_no_pregnancies"]["violations"], 50)
        self.assertEqual(rules["bmi_range"]["violations"], 50)
        self.assertAlmostEqual(r["score"], 1 - 200 / 2000, places=3)
        self.assertEqual({w["id"] for w in r["worst_rules"][:4]},
                         {"sbp_above_dbp", "hba1c_range", "male_no_pregnancies", "bmi_range"})

    def test_real_data_errors_are_the_baseline(self):
        r = CL.clinical_report(self.bad, self.bad, self.spec)     # same error rate as "real"
        self.assertEqual(r["score"], 1.0)

    def test_missing_columns_skip_and_column_map(self):
        renamed = self.bad.rename(columns={"sbp": "SystolicBP", "dbp": "DiastolicBP"})
        r1 = CL.check_rules(renamed, self.spec)
        self.assertIn("sbp_above_dbp", [s["id"] for s in r1["skipped"]])
        r2 = CL.check_rules(renamed, self.spec, column_map={"sbp": "SystolicBP", "dbp": "DiastolicBP"})
        self.assertEqual(r2["rules"]["sbp_above_dbp"]["violations"], 50)

    def test_missing_values_are_not_violations(self):
        df = self.good.copy()
        df.loc[:9, "sbp"] = np.nan
        r = CL.check_rules(df, self.spec)
        self.assertEqual(r["rules"]["sbp_above_dbp"]["applicable_rows"], len(df) - 10)
        self.assertEqual(r["rules"]["sbp_above_dbp"]["violations"], 0)

    def test_bad_rules_are_rejected_or_reported(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "r.yaml"
            p.write_text("rules:\n  - id: a\n    columns: [age]\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                CL.load_rules(p)
            p.write_text("rules:\n  - id: a\n    columns: [age]\n    check: age.nonexistent()\n", encoding="utf-8")
            r = CL.check_rules(self.good, CL.load_rules(p))
            self.assertIn("error", r["skipped"][0])
            p.write_text("rules:\n  - id: a\n    columns: [age]\n    check: __import__('os')\n", encoding="utf-8")
            r = CL.check_rules(self.good, CL.load_rules(p))        # no builtins available
            self.assertIn("error", r["skipped"][0])

    def test_spec_parsing_keeps_windows_paths(self):
        self.assertEqual(CL.parse_spec(["rules/a.yaml:patients", r"C:\x\a.yaml"]),
                         [{"file": "rules/a.yaml", "table": "patients", "column_map": {}},
                          {"file": r"C:\x\a.yaml", "table": None, "column_map": {}}])

    def test_evaluator_reports_clinical_rules(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for k, df in {"real": self.real, "good": self.good, "bad": self.bad}.items():
                (root / k).mkdir()
                df.to_csv(root / k / "patients.csv", index=False)
            cfg = {"seed": 0, "clinical_rules": ["health_ehr_flat.yaml:patients"]}
            reps = {k: evaluate_dataset(root / "real", root / k, cfg) for k in ("good", "bad")}
            self.assertEqual(reps["good"]["clinical"], 1.0)
            self.assertAlmostEqual(reps["bad"]["clinical"], 0.9, places=3)
            md = to_markdown(reps["bad"])
            self.assertIn("clinical rules: health_ehr_flat", md)
            self.assertIn("clinical", compare(reps).splitlines()[0])


if __name__ == "__main__":
    unittest.main()
