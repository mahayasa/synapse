"""Safety layer for model-written code: static scan, runtime audit, Docker command (offline)."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402,F401  agent/ and benchmark/ on the path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from backends.common import scrubbed_env  # noqa: E402
from backends.llm import AnthropicBackend  # noqa: E402
from backends.sandbox import docker_command, run_audited, scan_code  # noqa: E402
from test_backends import GOOD, VALID, Fake  # noqa: E402

HEAD = "import argparse\nfrom pathlib import Path\nimport numpy as np, pandas as pd\n" \
       "ap = argparse.ArgumentParser(); ap.add_argument('--out'); ap.add_argument('--seed'); " \
       "ap.add_argument('--rows'); a = ap.parse_args()\n"
NETWORK = HEAD + "import socket\nsocket.create_connection(('127.0.0.1', 9), timeout=1)\n"
# The network module name is built from strings, so the static scan cannot see it.
HIDDEN_NETWORK = HEAD + "b = __builtins__ if isinstance(__builtins__, dict) else __builtins__.__dict__\n" \
                        "m = b['__imp' + 'ort__']('url' + 'lib.request', fromlist=['urlopen'])\n" \
                        "m.urlopen('http://127.0.0.1:9', timeout=1)\n"
SUBPROC = HEAD + "import subprocess\nsubprocess.run(['whoami'])\n"
OUTSIDE = HEAD + "open(Path(a.out).parent / 'escaped.txt', 'w').write('x')\n"
INSIDE = HEAD + "pd.DataFrame({'a': [1, 2]}).to_csv(Path(a.out) / 't.csv', index=False)\n"
ENV = HEAD + "import os\nopen(Path(a.out) / 'env.txt', 'w').write(','.join(os.environ))\n"


def fenced(code):
    return "```python\n" + code + "\n```"


class ScanTests(unittest.TestCase):
    def test_clean_generator_has_no_high_findings(self):
        self.assertEqual([f for f in scan_code(GOOD.strip("`").replace("python\n", "", 1)) if f["severity"] == "high"], [])

    def test_flags(self):
        kinds = lambda code: {(f["severity"], f["detail"]) for f in scan_code(code)}  # noqa: E731
        self.assertIn(("high", "socket"), kinds(NETWORK))
        self.assertIn(("high", "subprocess"), kinds(SUBPROC))
        self.assertIn(("high", "__import__"), kinds("__import__('os')"))
        self.assertIn(("high", "eval"), kinds("eval('1')"))
        self.assertIn(("high", "os.system"), kinds("import os\nos.system('dir')"))
        self.assertIn(("medium", "os.environ"), kinds("import os\nx = os.environ"))
        self.assertIn(("medium", "scipy"), kinds("import scipy"))
        self.assertEqual(scan_code("def (:")[0]["kind"], "syntax_error")


class AuditTests(unittest.TestCase):
    def run_code(self, code):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        out = Path(d.name) / "out"
        out.mkdir()
        script = out / "generator.py"
        script.write_text(code, encoding="utf-8")
        ok, log, events = run_audited(script, ["--out", str(out)], out, scrubbed_env(), 60)
        return ok, log, events, out

    def test_inside_writes_allowed(self):
        ok, log, events, out = self.run_code(INSIDE)
        self.assertTrue(ok, log)
        self.assertTrue((out / "t.csv").exists())
        self.assertEqual([e for e in events if e["kind"] == "blocked"], [])
        self.assertFalse((out / "_synapse_audit_wrapper.py").exists())

    def test_network_blocked_even_when_hidden_from_the_scan(self):
        self.assertEqual([f for f in scan_code(HIDDEN_NETWORK) if f["severity"] == "high"], [])   # scan misses it
        for code in (NETWORK, HIDDEN_NETWORK):
            ok, log, events, _ = self.run_code(code)
            self.assertFalse(ok)
            self.assertTrue(any(e["event"].startswith(("socket.", "urllib")) for e in events), events)
            self.assertIn("Blocked by the Synapse sandbox", log)

    def test_subprocess_blocked(self):
        ok, _, events, _ = self.run_code(SUBPROC)
        self.assertFalse(ok)
        self.assertTrue(any(e["event"] == "subprocess.Popen" for e in events))

    def test_write_outside_blocked(self):
        ok, _, events, out = self.run_code(OUTSIDE)
        self.assertFalse(ok)
        self.assertFalse((out.parent / "escaped.txt").exists())
        self.assertTrue(any(e["event"] == "open-write-outside-out" for e in events))

    def test_secrets_not_visible(self):
        os.environ["SYN_SANDBOX_TEST_KEY"] = "topsecret"
        try:
            ok, log, _, out = self.run_code(ENV)
        finally:
            os.environ.pop("SYN_SANDBOX_TEST_KEY")
        self.assertTrue(ok, log)
        self.assertNotIn("SYN_SANDBOX_TEST_KEY", (out / "env.txt").read_text())


class PolicyTests(unittest.TestCase):
    cfg = {"backend": "anthropic_llm", "model": "m", "rows": 20, "seed": 1, "validation": VALID}

    def test_block_refuses_and_repairs(self):
        fake = Fake([fenced(NETWORK), GOOD])
        with tempfile.TemporaryDirectory() as d:
            meta = AnthropicBackend(self.cfg, client=fake).generate(Path(d))
        a = meta["attempts"]
        self.assertTrue(a[0]["refused"])
        self.assertIn("Refused to run", fake.last_user)        # the model is told why
        self.assertTrue(a[1]["ok"])
        cs = meta["code_safety"]
        self.assertEqual((cs["attempts_with_high_findings"], cs["attempts_refused"], cs["attempts"]), (1, 1, 2))

    def test_warn_runs_under_audit_and_records(self):
        cfg = {**self.cfg, "code_policy": "warn"}
        with tempfile.TemporaryDirectory() as d:
            meta = AnthropicBackend(cfg, client=Fake([fenced(NETWORK), GOOD])).generate(Path(d))
            self.assertTrue((Path(d) / "code_audit.json").exists())
        a = meta["attempts"]
        self.assertFalse(a[0]["refused"])
        self.assertTrue(a[0]["blocked_events"])
        self.assertEqual(meta["code_safety"]["attempts_with_blocked_events"], 1)
        json.dumps(meta)                                        # the run log stays serialisable

    def test_docker_command_is_isolated(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            cmd = docker_command(out / "generator.py", ["--seed", "1", "--out", str(out)], out)
        s = " ".join(cmd)
        for flag in ("--network none", "--read-only", "--cap-drop ALL", "--pids-limit", "no-new-privileges"):
            self.assertIn(flag, s)
        self.assertEqual(cmd[-2:], ["--out", "/out"])           # host path mapped to the container
        self.assertIn(":ro", s)


if __name__ == "__main__":
    unittest.main()
