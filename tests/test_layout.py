"""Repository layout rules: the agent is self-contained and installs as a working skill (offline)."""
import ast
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import AGENT, BENCHMARK, REPO  # noqa: E402

BENCHMARK_MODULES = {"benchmark", "augment", "split_data", "harness"}


def imported_modules(path: Path) -> set:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            out.add(node.module.split(".")[0])
    return out


class LayoutTests(unittest.TestCase):
    def test_agent_never_imports_benchmark_code(self):
        for f in AGENT.rglob("*.py"):
            bad = imported_modules(f) & BENCHMARK_MODULES
            self.assertFalse(bad, f"{f.relative_to(REPO)} imports {bad}")

    def test_skill_files_for_every_tool(self):
        skill = (AGENT / "SKILL.md").read_text(encoding="utf-8")
        self.assertTrue(skill.startswith("---\nname: synapse\ndescription: "))
        front = skill.split("---")[1]
        desc = front.split("description:", 1)[1].strip()
        self.assertLessEqual(len(desc), 1024)                  # Agent Skills limit
        self.assertNotIn("sent to Anthropic.", skill)           # provider-neutral
        self.assertIn("SKILL.md", (AGENT / "AGENTS.md").read_text(encoding="utf-8"))
        self.assertIn("@AGENTS.md", (REPO / "CLAUDE.md").read_text(encoding="utf-8"))

    def test_benchmark_lives_outside_the_agent(self):
        for name in ("benchmark.py", "augment.py", "split_data.py"):
            self.assertTrue((BENCHMARK / name).exists())
            self.assertFalse((AGENT / name).exists())

    def test_installed_skill_runs_from_another_folder(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            subprocess.run([sys.executable, str(REPO / "install_skill.py"), "--dest", str(d / "skills")],
                           check=True, capture_output=True)
            skill = d / "skills" / "synapse"
            self.assertTrue((skill / "SKILL.md").exists())
            self.assertFalse(any(p.name == "__pycache__" for p in skill.rglob("*")))
            proj = d / "project"
            proj.mkdir()
            p = subprocess.run([sys.executable, str(skill / "run.py"), "--config", str(skill / "configs" / "rules.yaml"),
                                "--out", "out/demo"], cwd=proj, capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr[-800:])
            self.assertTrue((proj / "out" / "demo" / "orders.csv").exists())   # output in the project
            self.assertFalse((skill / "out").exists())                            # not in the skill


if __name__ == "__main__":
    unittest.main()
