"""Pure-stdlib tests for held-out evaluation aggregation (no torch needed)."""
import importlib.util
import math
import unittest
from pathlib import Path

# Load the stdlib helper directly so this test runs without importing the
# package __init__ (which eagerly imports torch/model code).
_PATH = Path(__file__).resolve().parents[1] / "genesis_model" / "eval_metrics.py"
_spec = importlib.util.spec_from_file_location("genesis_eval_metrics", _PATH)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
combine_per_file_metrics = _mod.combine_per_file_metrics


class EvalMetricsTests(unittest.TestCase):
    def test_combines_all_files_by_scored_tokens_not_first_file_only(self):
        rows = {
            "a.txt": {"tokens": 100, "blocks": 2, "scored_tokens": 50, "bytes": 120,
                      "loss": 2.0, "perplexity": round(math.exp(2.0), 4), "bits_per_byte": 1.2},
            "b.txt": {"tokens": 300, "blocks": 4, "scored_tokens": 150, "bytes": 480,
                      "loss": 4.0, "perplexity": round(math.exp(4.0), 4), "bits_per_byte": 1.6},
        }
        out = combine_per_file_metrics(rows)
        self.assertEqual(out["tokens"], 400)
        self.assertEqual(out["blocks"], 6)
        self.assertEqual(out["scored_tokens"], 200)
        self.assertEqual(out["bytes"], 600)
        self.assertAlmostEqual(out["loss"], (2.0 * 50 + 4.0 * 150) / 200, places=6)
        self.assertAlmostEqual(out["perplexity"], round(math.exp(out["loss"]), 4), places=4)
        self.assertAlmostEqual(out["bits_per_byte"], (2.0 * 50 + 4.0 * 150) / math.log(2) / 600, places=6)

    def test_handles_empty_or_unscored_rows(self):
        out = combine_per_file_metrics({"a.txt": {"tokens": 3, "loss": None, "scored_tokens": 0}})
        self.assertEqual(out["tokens"], 3)
        self.assertEqual(out["scored_tokens"], 0)
        self.assertIsNone(out["loss"])
        self.assertIsNone(out["perplexity"])
        self.assertIsNone(out["bits_per_byte"])
        self.assertIsNone(combine_per_file_metrics({})["loss"])


if __name__ == "__main__":
    unittest.main()
