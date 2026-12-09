"""Reasoning-model output (DeepSeek-R1 style, Qwen3/Kimi thinking modes) is cleaned (offline)."""
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402,F401  agent/ and benchmark/ on the path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from backends.common import extract_code, strip_reasoning  # noqa: E402
from backends.llm import AnthropicBackend  # noqa: E402
from test_backends import GOOD, VALID, Fake  # noqa: E402

THINK = "<think>\nThe user wants a table. Maybe ```python print('wrong')``` and 1,2,3 rows...\n</think>\n"


class ReasoningTests(unittest.TestCase):
    def test_strip_variants(self):
        self.assertEqual(strip_reasoning(THINK + "answer"), ("answer", len(THINK)))
        self.assertEqual(strip_reasoning("<thinking>x</thinking>ok")[0], "ok")
        self.assertEqual(strip_reasoning("cut-off reasoning without opening tag</think>\nok")[0], "ok")
        self.assertEqual(strip_reasoning("<think>never closed, ran out of tokens")[0], "")
        self.assertEqual(strip_reasoning("plain answer"), ("plain answer", 0))

    def test_code_inside_reasoning_is_not_picked(self):
        text, _ = strip_reasoning(THINK + GOOD)
        self.assertNotIn("wrong", extract_code(text))

    def test_write_generator_with_thinking_model(self):
        cfg = {"backend": "anthropic_llm", "model": "m", "rows": 20, "seed": 1, "validation": VALID}
        with tempfile.TemporaryDirectory() as d:
            meta = AnthropicBackend(cfg, client=Fake([THINK + GOOD])).generate(Path(d))
            self.assertGreater(meta["reasoning_chars_removed"], 0)
            self.assertEqual(meta["attempts"][-1]["ok"], True)

    def test_direct_rows_with_thinking_model(self):
        csv_t = THINK + "t_id,v\n" + "\n".join(f"{i},{i * 2}" for i in range(1, 6))
        cfg = {"backend": "anthropic_llm", "model": "m", "mode": "direct_rows", "rows_per_call": 5,
               "tables": [{"name": "t", "rows": 5, "columns": "t_id, v"}]}
        with tempfile.TemporaryDirectory() as d:
            meta = AnthropicBackend(cfg, client=Fake([csv_t])).generate(Path(d))
            self.assertEqual(meta["tables"], {"t": 5})
            df = pd.read_csv(Path(d) / "t.csv")
            self.assertEqual(list(df.columns), ["t_id", "v"])     # no reasoning text in the CSV


if __name__ == "__main__":
    unittest.main()
