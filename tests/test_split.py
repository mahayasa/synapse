"""split_data.py: disjoint, stratified and grouped splits (offline)."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402,F401  agent/ and benchmark/ on the path
from split_data import DEFAULT, split  # noqa: E402


class SplitTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.df = pd.DataFrame({"id": range(1000), "user_id": rng.integers(0, 50, 1000),
                                "y": (rng.random(1000) < 0.15).astype(int)})

    def test_disjoint_complete_and_sized(self):
        parts = split(self.df, DEFAULT, seed=1)
        ids = [set(p["id"]) for p in parts.values()]
        self.assertEqual(sum(len(s) for s in ids), 1000)
        self.assertEqual(len(set().union(*ids)), 1000)
        self.assertEqual(len(parts["train"]), 400)

    def test_stratified(self):
        parts = split(self.df, DEFAULT, seed=1, stratify="y")
        for p in parts.values():
            self.assertAlmostEqual(p["y"].mean(), self.df["y"].mean(), delta=0.01)

    def test_grouped_keeps_entities_whole(self):
        parts = split(self.df, DEFAULT, seed=1, group="user_id")
        users = [set(p["user_id"]) for p in parts.values()]
        for i in range(len(users)):
            for j in range(i + 1, len(users)):
                self.assertFalse(users[i] & users[j])

    def test_shares_must_sum_to_one(self):
        with self.assertRaises(ValueError):
            split(self.df, {"train": 0.5, "holdout": 0.2})

    def test_deterministic(self):
        a, b = split(self.df, DEFAULT, seed=3), split(self.df, DEFAULT, seed=3)
        pd.testing.assert_frame_equal(a["audit"], b["audit"])


if __name__ == "__main__":
    unittest.main()
