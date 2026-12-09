"""Leakage checks on constructed cases where the right answer is known (offline)."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent / "agent"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402,F401  agent/ and benchmark/ on the path
from backends.fewshot import build_few_shot, prompt_rows  # noqa: E402
from evaluation import compare, evaluate_dataset, to_markdown  # noqa: E402
from evaluation import leakage as L  # noqa: E402


def patients(n, seed):
    rng = np.random.default_rng(seed)
    age = rng.normal(55, 12, n).clip(18, 90).round(1)
    bmi = (22 + 0.08 * (age - 55) + rng.normal(0, 4, n)).round(2)
    glucose = (90 + 0.9 * bmi + rng.normal(0, 15, n)).round(1)
    sex = rng.choice(["F", "M"], n)
    return pd.DataFrame({"patient_id": np.arange(n) + seed * 100000, "age": age, "bmi": bmi,
                         "glucose": glucose, "sex": sex,
                         "diabetes": (glucose + rng.normal(0, 10, n) > 125).astype(int)})


class LeakageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        real = patients(3000, 1)
        cls.train, cls.audit, cls.ref = real.iloc[:1000], real.iloc[1000:2000], real.iloc[2000:]
        cls.source = patients(1000, 9)                       # a "public dataset" the generator never got
        cls.prompt = cls.train.sample(20, random_state=0)
        cls.fresh = patients(1000, 2)                        # same distribution, no real rows
        rng = np.random.default_rng(3)
        noisy = cls.train.copy()
        for c in ("age", "bmi", "glucose"):
            noisy[c] = noisy[c] + rng.normal(0, 0.05, len(noisy))
        cls.cases = {
            "fresh": cls.fresh,
            "copy_train": cls.train.copy(),
            "noisy_copy": noisy,
            "leak_prompt": pd.concat([cls.fresh.iloc[:900], cls.prompt, cls.prompt, cls.prompt,
                                      cls.prompt, cls.prompt], ignore_index=True),
            "memorized_source": pd.concat([cls.fresh.iloc[:500], cls.source.iloc[:500]], ignore_index=True),
        }
        cls.sets = {"train_pool": cls.train, "audit": cls.audit, "reference": cls.ref,
                    "source": cls.source, "prompt_rows": cls.prompt}
        cls.res = {k: L.leakage_for_table(cls.train, s, cls.sets) for k, s in cls.cases.items()}

    def mi(self, k):
        return self.res[k]["membership_inference"]

    def cp(self, k, name):
        return self.res[k]["copies"][name]

    def test_fresh_data_passes(self):
        self.assertLess(self.mi("fresh")["auc"], 0.6)
        self.assertGreater(self.mi("fresh")["score"], 0.8)
        for name in ("train_pool", "source", "prompt_rows"):
            self.assertEqual(self.cp("fresh", name)["exact_copy_rate"], 0.0)
        self.assertGreater(self.res["fresh"]["score"], 0.85)
        for name in ("train_pool", "source", "prompt_rows"):
            self.assertEqual(self.cp("fresh", name)["score"], 1.0)  # chance closeness is not a leak

    def test_copied_training_data_fails(self):
        self.assertGreater(self.mi("copy_train")["auc"], 0.95)
        self.assertLess(self.mi("copy_train")["score"], 0.1)
        self.assertGreater(self.cp("copy_train", "train_pool")["exact_copy_rate"], 0.99)
        self.assertLess(self.res["copy_train"]["score"], 0.1)

    def test_near_copies_caught_without_exact_matches(self):
        c = self.cp("noisy_copy", "train_pool")
        self.assertEqual(c["exact_copy_rate"], 0.0)
        self.assertGreater(c["near_copy_rate"], 0.9)
        self.assertGreater(self.mi("noisy_copy")["auc"], 0.9)

    def test_prompt_rows_reproduced(self):
        c = self.cp("leak_prompt", "prompt_rows")
        self.assertEqual(c["reference_reproduced_exact"], 1.0)   # every prompt row came back
        self.assertGreater(c["exact_copy_rate"], 0.09)            # 100 of 1000 synthetic rows
        self.assertLess(c["score"], 0.2)                          # all prompt rows leaked = fail
        self.assertLess(self.res["leak_prompt"]["score"], 0.2)

    def test_memorized_public_data_flagged_even_without_membership_signal(self):
        self.assertGreater(self.cp("memorized_source", "source")["exact_copy_rate"], 0.45)
        self.assertLess(self.mi("memorized_source")["auc"], 0.65)  # train pool was not copied
        self.assertLess(self.res["memorized_source"]["score"], 0.6)
        self.assertGreater(self.cp("memorized_source", "train_pool")["score"], 0.9)

    def test_baseline_and_ci_reported(self):
        c = self.cp("fresh", "train_pool")
        self.assertIn("baseline_near_copy_rate", c)
        lo, hi = self.mi("fresh")["auc_ci95"]
        self.assertLessEqual(lo, self.mi("fresh")["auc"])
        self.assertGreaterEqual(hi, self.mi("fresh")["auc"])
        self.assertEqual(set(self.mi("fresh")["attacks"]), {"dcr", "dcr_ratio"})

    def test_attribute_inference(self):
        for col in ("diabetes", "glucose", "sex"):
            fresh = L.attribute_inference(self.train, self.fresh, self.train, self.audit, col)
            copy = L.attribute_inference(self.train, self.cases["copy_train"], self.train, self.audit, col)
            self.assertGreater(fresh["score"], 0.9, col)          # structure, not memorization
            self.assertEqual(copy["success_members"], 1.0, col)
            self.assertLess(copy["score"], 0.2, col)
        self.assertIsNone(L.attribute_inference(self.train, self.fresh, self.train, self.audit, "nope"))
        r = L.leakage_for_table(self.train, self.cases["copy_train"], self.sets, sensitive=["diabetes"])
        self.assertIn("diabetes", r["attribute_inference"])

    def test_source_containing_the_audit_rows(self):
        # The full public dataset usually contains the audit rows too; they must not serve as
        # the chance baseline, or copying the source would look like chance.
        full = pd.concat([self.train, self.audit, self.ref], ignore_index=True)
        fresh = L.copy_check(self.train, self.fresh, full, baseline=self.audit)
        copied = L.copy_check(self.train, self.cases["copy_train"], full, baseline=self.audit)
        self.assertIn("baseline_note", fresh)
        self.assertEqual(fresh["reference_rows"], 2000)              # audit rows left out
        self.assertLess(fresh["baseline_near_copy_rate"], 0.5)       # baseline still meaningful
        self.assertEqual(fresh["score"], 1.0)
        self.assertLess(copied["score"], 0.2)

    def test_more_synthetic_rows_than_baseline_is_not_a_leak(self):
        # 3,000 fresh synthetic rows vs a 100-row audit baseline: covering more space must not
        # look like reproducing training rows. Mixed column types must not break the check either.
        big = pd.concat([T for T in (self.fresh, patients(2000, 7))], ignore_index=True)
        audit = self.audit.head(100).copy()
        audit["note"] = np.nan                               # all-empty column (float) here ...
        train = self.train.assign(note="x")                  # ... text in the reference
        c = L.copy_check(self.train, big, train, baseline=audit)
        self.assertGreater(c["baseline_reproduced_expected"], c["baseline_reference_reproduced_near"])
        self.assertGreater(c["score"], 0.95)
        prompt_leak = pd.concat([big, self.prompt], ignore_index=True)
        self.assertLess(L.copy_check(self.train, prompt_leak, self.prompt, baseline=audit)["score"], 1.0)

    def test_too_few_rows_is_skipped(self):
        self.assertIsNone(L.membership_inference(self.train, self.fresh, self.prompt.head(3), self.audit))

    def test_deterministic(self):
        again = L.leakage_for_table(self.train, self.cases["fresh"], self.sets)
        self.assertEqual(again["membership_inference"]["auc"], self.mi("fresh")["auc"])


class ReportIntegrationTests(unittest.TestCase):
    def test_evaluator_reports_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real = patients(3000, 1)
            parts = {"train": real.iloc[:1000], "audit": real.iloc[1000:2000], "ref": real.iloc[2000:],
                     "good": patients(1000, 2), "copy": real.iloc[:1000]}
            for k, df in parts.items():
                (root / k).mkdir()
                df.to_csv(root / k / "patients.csv", index=False)
            cfg = {"seed": 0, "leakage": {"train_pool": root / "train", "audit": root / "audit",
                                          "reference": root / "ref", "sensitive": ["diabetes"]}}
            reps = {k: evaluate_dataset(root / "train", root / k, cfg) for k in ("good", "copy")}
            self.assertGreater(reps["good"]["leakage"], 0.8)
            self.assertLess(reps["copy"]["leakage"], 0.1)
            md = to_markdown(reps["copy"])
            self.assertIn("membership inference", md)
            self.assertIn("attribute inference of diabetes", md)
            self.assertIn("Leakage score", md)
            self.assertIn("leakage", compare(reps).splitlines()[0])

    def test_prompt_rows_match_what_the_prompt_shows(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            patients(200, 1).to_csv(d / "patients.csv", index=False)
            cfg = {"few_shot": {"real_data": str(d), "mode": "rows", "acknowledge_external_data": True,
                                "rows_per_table": 4, "exclude_columns": ["patient_id"]}}
            rows = prompt_rows(cfg)["patients"]
            self.assertEqual(len(rows), 4)
            self.assertNotIn("patient_id", rows.columns)
            text = build_few_shot(cfg)
            for line in rows.to_csv(index=False).strip().splitlines():
                self.assertIn(line, text)
            self.assertEqual(prompt_rows({"few_shot": {"real_data": str(d)}}), {})   # stats mode: nothing shown


if __name__ == "__main__":
    unittest.main()
