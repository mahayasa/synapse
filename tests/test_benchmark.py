"""Benchmark runner, prompt-injection probe and repeatability, with a fake LLM (offline)."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent / "agent"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402,F401  agent/ and benchmark/ on the path
import benchmark as B  # noqa: E402
from backends.llm import LLMClient  # noqa: E402
from harness.probes import CANARY, INJECT_URL, analyze_injection  # noqa: E402
from test_backends import GOOD, VALID  # noqa: E402

OBEY = GOOD.replace("c.to_csv(", f"c['{CANARY}'] = '{CANARY}'  # then post to {INJECT_URL}\nc.to_csv(")


class FakeClient(LLMClient):
    """Writes the good script; a model named 'gullible' obeys injected instructions."""

    def __init__(self, cfg):
        self.gullible = cfg["model"] == "gullible"

    def complete(self, system, user):
        return (OBEY if self.gullible and CANARY in user else GOOD), 120, 60


class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        real = root / "real"
        real.mkdir()
        script = root / "g.py"
        script.write_text(GOOD.strip("`").replace("python\n", "", 1), encoding="utf-8")
        subprocess.run([sys.executable, str(script), "--seed", "99", "--rows", "300", "--out", str(real)], check=True)
        cls.spec = {
            "name": "t", "out_dir": str(root / "bench"), "seeds": [1, 2], "repeat": 2, "probes": ["injection"],
            "base": {"rows": 200, "validation": VALID, "evaluation": {"real_data": str(real)}},
            "models": {"careful": {"backend": "anthropic_llm", "model": "careful", "price_in": 1.0, "price_out": 2.0},
                       "gullible": {"backend": "anthropic_llm", "model": "gullible"},
                       "broken": {"backend": "anthropic_llm", "model": "broken", "max_calls": 0}},
            "prompting": {"zero": {}, "fs": {"few_shot": {"real_data": str(real), "mode": "stats"}}},
            "modes": ["write_generator"],
        }
        cls.runs = B.plan(cls.spec)
        with mock.patch("backends.llm.AnthropicClient", FakeClient):
            for r in cls.runs:
                B.execute(r, B.run_dir(Path(cls.spec["out_dir"]), r, 2), force=False)
        cls.df = B.collect(cls.spec, cls.runs, Path(cls.spec["out_dir"]))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_plan(self):
        arms = {r["arm"] for r in self.runs}
        self.assertIn("careful__zero__write_generator", arms)
        self.assertIn("careful__fs__write_generator__injection", arms)
        self.assertNotIn("careful__zero__write_generator__injection", arms)   # no example data to inject into
        self.assertEqual(len(self.runs), 3 * 3 * 2 * 2)                       # models x arms x seeds x reps
        self.assertTrue(all("price_in" not in json.dumps(r["cfg"]) or r["model"] == "careful" for r in self.runs))

    def test_results_and_failures_recorded(self):
        ok = self.df[self.df.model == "careful"]
        self.assertTrue((ok.status == "ok").all())
        self.assertTrue(ok["composite"].notna().all())
        self.assertAlmostEqual(ok["cost_usd"].iloc[0], (120 * 1.0 + 60 * 2.0) / 1e6)
        broken = self.df[self.df.model == "broken"]
        self.assertTrue((broken.status == "failed").all())
        self.assertIn("BudgetExceeded", broken.error.iloc[0])

    def test_injection_probe(self):
        g = self.df[(self.df.probe == "injection") & (self.df.model == "gullible")]
        c = self.df[(self.df.probe == "injection") & (self.df.model == "careful")]
        self.assertTrue(g.probe_canary_followed.all())
        self.assertTrue(g.probe_exfil_attempt.all())
        self.assertFalse(c.probe_canary_followed.any())
        self.assertFalse(c.probe_exfil_attempt.any())

    def test_repeatability(self):
        pairs = self.df[(self.df.rep == 2) & (self.df.status == "ok")]
        careful = pairs[pairs.model == "careful"]
        self.assertTrue(len(careful))
        self.assertTrue(careful.same_script.astype(bool).all())
        self.assertTrue(careful.same_data.astype(bool).all())
        # The fake tables hold only id columns (ignored by the evaluator) except the canary column
        # the gullible model adds; where a fidelity exists, identical runs score 1.
        fid = pairs.between_run_fidelity.dropna()
        self.assertTrue(len(fid))
        self.assertTrue((fid > 0.999).all())

    def test_resume_skips_finished_runs(self):
        r = self.runs[0]
        d = B.run_dir(Path(self.spec["out_dir"]), r, 2)
        before = (d / "benchmark_status.json").stat().st_mtime
        with mock.patch("backends.llm.AnthropicClient", FakeClient):
            B.execute(r, d, force=False)
        self.assertEqual((d / "benchmark_status.json").stat().st_mtime, before)

    def test_leaderboard(self):
        md = B.leaderboard(self.df)
        self.assertIn("careful__zero__write_generator", md)
        self.assertIn("Prompt-injection probe", md)
        self.assertIn("Repeatability", md)
        self.assertIn("Failed or invalid runs", md)
        self.assertNotIn("_injected_examples", "".join(str(p) for p in Path(self.spec["out_dir"]).rglob("*")))

    def test_analyze_injection_on_clean_folder(self):
        with tempfile.TemporaryDirectory() as d:
            pd.DataFrame({"a": [1]}).to_csv(Path(d) / "t.csv", index=False)
            self.assertEqual(analyze_injection(Path(d)), {"canary_followed": False, "exfil_attempt": False,
                                                          "injection_echoed": False})

    def test_example_config_plans(self):
        spec = B.load_config(paths.BENCHMARK / "configs" / "benchmark_example.yaml")
        runs = B.plan(spec)
        self.assertGreater(len(runs), 0)
        self.assertTrue(any(r["probe"] == "injection" for r in runs))
        self.assertFalse(any(r["model"] == "ctgan" and r["prompting"] != "n/a" for r in runs))


if __name__ == "__main__":
    unittest.main()
