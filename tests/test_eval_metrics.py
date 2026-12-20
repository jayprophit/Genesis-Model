"""Pure-stdlib tests for held-out evaluation aggregation (no torch needed)."""
import importlib.util
import math
import random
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
        for rows in ({}, None, {"a.txt": {"tokens": 3, "loss": None, "scored_tokens": 0}},
                     {"a.txt": {"tokens": 3, "blocks": 0, "scored_tokens": 0, "bytes": 0,
                                "nats_total": 0.0, "loss": None}}):
            out = combine_per_file_metrics(rows)
            self.assertEqual(out["scored_tokens"], 0)
            self.assertIsNone(out["loss"])
            self.assertIsNone(out["perplexity"])
            self.assertIsNone(out["bits_per_byte"])

    def test_rejects_negative_and_invalid_counts_fail_closed(self):
        base = {"tokens": 100, "blocks": 2, "scored_tokens": 50, "bytes": 120, "nats_total": 100.0}
        for key in ("tokens", "blocks", "scored_tokens", "bytes"):
            for bad in (-1, True, False, "12", 3.5):
                row = dict(base)
                row[key] = bad
                with self.subTest(key=key, bad=bad), self.assertRaises(ValueError):
                    combine_per_file_metrics({"a": row})
        with self.assertRaises(ValueError):
            combine_per_file_metrics({"a": "not-an-object"})
        with self.assertRaises(ValueError):
            combine_per_file_metrics(["not", "a", "dict"])

    def test_rejects_nonfinite_negative_or_missing_loss_and_nats(self):
        base = {"tokens": 100, "blocks": 2, "scored_tokens": 50, "bytes": 120}
        for field in ("loss", "nats_total"):
            for bad in (float("nan"), float("inf"), float("-inf"), -1.0, True, "1.0"):
                row = dict(base)
                row[field] = bad
                if field == "loss":
                    row["nats_total"] = 100.0
                with self.subTest(field=field, bad=bad), self.assertRaises(ValueError):
                    combine_per_file_metrics({"a": row})
        with self.assertRaises(ValueError):
            combine_per_file_metrics({"a": dict(base)})
        with self.assertRaises(ValueError):
            combine_per_file_metrics({"a": {**base, "loss": 2.0, "nats_total": 200.0}})

    def test_rejects_inconsistent_zero_scored_and_boundary_rows(self):
        bad_rows = [
            {"tokens": 10, "blocks": 0, "scored_tokens": 0, "bytes": 0, "loss": 0.0},
            {"tokens": 10, "blocks": 0, "scored_tokens": 0, "bytes": 0, "loss": None, "nats_total": 1.0},
            {"tokens": 10, "blocks": 1, "scored_tokens": 0, "bytes": 0, "loss": None},
            {"tokens": 10, "blocks": 0, "scored_tokens": 0, "bytes": 5, "loss": None},
            {"tokens": 10, "blocks": 1, "scored_tokens": 0, "bytes": 0, "loss": None, "perplexity": 1.0},
            {"tokens": 10, "blocks": 0, "scored_tokens": 5, "bytes": 10, "nats_total": 5.0},
            {"tokens": 4, "blocks": 1, "scored_tokens": 5, "bytes": 10, "nats_total": 5.0},
            {"tokens": 10, "blocks": 1, "scored_tokens": 5, "bytes": 0, "nats_total": 5.0},
        ]
        for row in bad_rows:
            with self.subTest(row=row), self.assertRaises(ValueError):
                combine_per_file_metrics({"a": row})

    def test_property_random_valid_rows_aggregate_exactly(self):
        rng = random.Random(20261220)
        for _ in range(80):
            rows = {}
            expected = {"tokens": 0, "blocks": 0, "scored_tokens": 0, "bytes": 0, "nats": 0.0}
            for i in range(rng.randint(1, 7)):
                scored = rng.randint(1, 2000)
                blocks = rng.randint(1, 40)
                tokens = scored + rng.randint(0, 5)
                nbytes = rng.randint(scored, scored * 4)
                nats = rng.random() * scored * 8.0
                loss = round(nats / scored, 6)
                # Keep loss consistent with the rounded field accepted by validation.
                rows[f"f{i}"] = {
                    "tokens": tokens, "blocks": blocks, "scored_tokens": scored,
                    "bytes": nbytes, "nats_total": nats, "loss": loss,
                }
                expected["tokens"] += tokens
                expected["blocks"] += blocks
                expected["scored_tokens"] += scored
                expected["bytes"] += nbytes
                expected["nats"] += nats
            out = combine_per_file_metrics(rows)
            self.assertEqual(out["tokens"], expected["tokens"])
            self.assertEqual(out["blocks"], expected["blocks"])
            self.assertEqual(out["scored_tokens"], expected["scored_tokens"])
            self.assertEqual(out["bytes"], expected["bytes"])
            self.assertAlmostEqual(out["nats_total"], expected["nats"], places=6)
            self.assertAlmostEqual(out["loss"], round(expected["nats"] / expected["scored_tokens"], 6), places=6)
            self.assertAlmostEqual(out["bits_per_byte"], round(expected["nats"] / math.log(2) / expected["bytes"], 6), places=6)
            self.assertTrue(math.isfinite(out["perplexity"]))
            self.assertTrue(math.isfinite(out["bits_per_byte"]))


if __name__ == "__main__":
    unittest.main()
