"""Omics (gene x sample) and time-series metrics on constructed cases (offline)."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent / "agent"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402,F401  agent/ and benchmark/ on the path
from evaluation import evaluate_dataset, to_markdown  # noqa: E402
from evaluation.omics import omics_report  # noqa: E402
from evaluation.timeseries import dtw, timeseries_report  # noqa: E402


def counts(seed, genes=600, samples=12, realistic=True):
    """NB counts with heavy-tailed gene means, varying library sizes and 10% DE genes."""
    rng = np.random.default_rng(seed)
    base = rng.lognormal(3, 2, genes)
    cond = np.array(["control"] * (samples // 2) + ["treated"] * (samples - samples // 2))
    de = rng.random(genes) < 0.10
    lfc = np.where(de, rng.normal(0, 2, genes), 0)
    if realistic:
        lib = rng.lognormal(0, 0.3, samples)
        disp = 0.05 + 2 / np.sqrt(base)
        mu = base[:, None] * lib[None, :] * np.where(cond == "treated", 2.0 ** lfc[:, None], 1)
        n = 1 / disp[:, None]
        x = rng.negative_binomial(n, n / (n + mu))
    else:                                        # Poisson, equal libraries, flat means, no signal
        mu = np.full((genes, samples), base.mean())
        x = rng.poisson(mu)
    sid = [f"S{i:02d}" for i in range(samples)]
    m = pd.DataFrame(x, columns=sid)
    m.insert(0, "gene_id", [f"G{i:04d}" for i in range(genes)])
    meta = pd.DataFrame({"sample_id": sid, "condition": cond})
    truth = pd.DataFrame({"gene_id": m["gene_id"], "is_de": de})
    return m, meta, truth


def daily(seed, users=25, days=84, realistic=True):
    rng = np.random.default_rng(seed)
    rows = []
    dates = pd.date_range("2025-01-06", periods=days, freq="D")
    for u in range(users):
        base = rng.lognormal(np.log(7000), 0.3)
        level = 0.0
        for d in dates:
            if realistic:
                level = 0.7 * level + rng.normal(0, 0.15)                    # smooth day-to-day
                weekend = 0.75 if d.dayofweek >= 5 else 1.0
                steps = base * weekend * np.exp(level)
            else:
                steps = rng.uniform(500, 20000)                              # independent noise
            rows.append({"user_id": u, "date": d.date().isoformat(), "steps": round(steps),
                         "active_minutes": round(steps / 120 + rng.normal(0, 5))})
    return pd.DataFrame(rows)


class OmicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.real = counts(1)
        cls.good = omics_report(cls.real[0], counts(2)[0], cls.real[1], counts(2)[1], "condition", counts(2)[2])
        bad = counts(3, realistic=False)
        cls.bad = omics_report(cls.real[0], bad[0], cls.real[1], bad[1], "condition", bad[2])

    def test_good_beats_bad(self):
        self.assertGreater(self.good["score"], 0.75)
        self.assertGreater(self.good["score"], self.bad["score"] + 0.3)
        for k in ("library_size", "gene_means", "zero_fraction", "mean_variance"):
            self.assertGreater(self.good["components"][k], self.bad["components"][k], k)

    def test_de_signal(self):
        self.assertGreater(self.good["de_recovery_auc"], 0.7)
        self.assertLess(abs(self.bad["de_recovery_auc"] - 0.5), 0.15)

    def test_condition_structure(self):
        self.assertIn("pca_structure", self.good["components"])
        self.assertGreater(self.good["components"]["pca_structure"], self.bad["components"]["pca_structure"])


class TimeSeriesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        real = daily(1)
        cls.good = timeseries_report(real, daily(2), "user_id", "date", ["steps", "active_minutes"])
        cls.bad = timeseries_report(real, daily(3, realistic=False), "user_id", "date", ["steps", "active_minutes"])

    def test_good_beats_bad(self):
        g, b = self.good["columns"]["steps"], self.bad["columns"]["steps"]
        self.assertGreater(g["score"], 0.8)
        self.assertGreater(g["autocorrelation"], b["autocorrelation"] + 0.5)
        self.assertGreater(g["median_acf1_synthetic"], 0.3)
        self.assertLess(abs(b["median_acf1_synthetic"]), 0.15)
        self.assertGreater(g["weekly_pattern"], b["weekly_pattern"])
        self.assertGreater(self.good["score"], self.bad["score"] + 0.2)

    def test_dtw(self):
        a = np.array([0, 1, 2, 3, 2, 1, 0], float)
        self.assertEqual(dtw(a, a), 0.0)
        self.assertEqual(dtw(a, np.array([0, 0, 1, 2, 3, 2, 1, 0], float)), 0.0)   # time shift absorbed
        self.assertGreater(dtw(a, a[::-1] + 3), 0)


class IntegrationTests(unittest.TestCase):
    def test_evaluator(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for k, (c, meta, truth), d in (("real", counts(1), daily(1)), ("syn", counts(2), daily(2))):
                (root / k).mkdir()
                c.to_csv(root / k / "counts.csv", index=False)
                meta.to_csv(root / k / "samples.csv", index=False)
                d.to_csv(root / k / "daily.csv", index=False)
                if k == "syn":
                    truth.to_csv(root / k / "truth.csv", index=False)
            cfg = {"omics": {"counts": "counts", "samples": "samples", "condition": "condition", "truth": "truth"},
                   "timeseries": [{"table": "daily", "entity": "user_id", "time": "date", "columns": ["steps"]}]}
            rep = evaluate_dataset(root / "real", root / "syn", cfg)
            self.assertNotIn("counts", rep["tables"])                    # no record metrics on the matrix
            self.assertGreater(rep["omics"], 0.7)
            self.assertGreater(rep["timeseries"], 0.7)
            md = to_markdown(rep)
            self.assertIn("Gene x sample matrix", md)
            self.assertIn("Time series `daily`", md)


if __name__ == "__main__":
    unittest.main()
