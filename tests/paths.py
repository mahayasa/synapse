"""Import paths for the tests: the agent (skill) code and the benchmark code."""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
AGENT = REPO / "agent"
BENCHMARK = REPO / "benchmark"
for p in (BENCHMARK, AGENT, REPO / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
