"""Pure-stdlib regression tests for exact UTF-8 byte accounting and fail-closed contamination reporting."""
import hashlib
import importlib.util
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


tokenizer_mod = _load("genesis_tokenizer_test", "genesis_model/tokenizer.py")
metrics = _load("genesis_eval_metrics_test", "genesis_model/eval_metrics.py")
integrity = _load("genesis_eval_integrity_test", "genesis_model/eval_integrity.py")
Tokenizer = tokenizer_mod.Tokenizer


class ByteAccountingTests(unittest.TestCase):
    def test_unicode_and_merged_bpe_tokens_count_exact_target_utf8_bytes(self):
        tok = Tokenizer.train(
            ["hello world hello world " * 4, "你好，世界。你好，世界。" * 4,
             "emoji 🧬🚀 emoji 🧬🚀 " * 3],
            vocab_size=340,
        )
        text = "hello 你好，世界。🧬🚀\n  café"
        ids = tok.encode(text)
        # All encoded bytes are preserved exactly by byte-level token expansion.
        self.assertEqual(tok.decode_bytes(ids), text.encode("utf-8"))
        # Context token excluded: targets are ids[1:] and their byte count is exact.
        target_bytes = metrics.target_byte_count(tok, ids[1:])
        self.assertEqual(target_bytes, len(tok.decode_bytes(ids[1:])))
        self.assertEqual(target_bytes, len(text.encode("utf-8")) - len(tok.token_bytes(ids[0])))
        # Merged token ids expand recursively to multiple bytes.
        merged = [i for i in ids if i >= tokenizer_mod.BASE_OFFSET]
        if merged:
            self.assertTrue(all(len(tok.token_bytes(i)) >= 2 for i in merged))
        # Character length would be wrong for multibyte text.
        self.assertLess(len(text), len(text.encode("utf-8")))

    def test_special_tokens_have_exact_utf8_bytes_and_can_be_skipped(self):
        tok = Tokenizer.train(["abc abc abc"], vocab_size=280)
        special = tok.id_of("<|tool_call|>")
        self.assertEqual(tok.byte_length([special]), len("<|tool_call|>".encode("utf-8")))
        self.assertEqual(tok.byte_length([special], skip_special=True), 0)
        self.assertEqual(tok.decode_bytes(tok.encode("<|tool_call|>")), b"<|tool_call|>")
        self.assertEqual(tok.byte_length([], skip_special=False), 0)
        # Invalid/out-of-range id never fabricates bytes.
        self.assertEqual(tok.token_bytes(-1), b"")
        self.assertEqual(tok.token_bytes(999999), b"")

    def test_combine_prefers_raw_nats_total_and_preserves_exact_bytes(self):
        rows = {
            "a": {"tokens": 100, "blocks": 2, "scored_tokens": 50, "bytes": 120,
                  "loss": 2.0, "nats_total": 100.0000001},
            "b": {"tokens": 300, "blocks": 4, "scored_tokens": 150, "bytes": 480,
                  "loss": 4.0, "nats_total": 599.9999999},
        }
        out = metrics.combine_per_file_metrics(rows)
        self.assertEqual(out["scored_tokens"], 200)
        self.assertEqual(out["bytes"], 600)
        nats = 700.0
        self.assertAlmostEqual(out["nats_total"], nats, places=6)
        self.assertAlmostEqual(out["loss"], round(nats / 200, 6), places=6)
        self.assertAlmostEqual(out["perplexity"], round(math.exp(nats / 200), 4), places=4)
        self.assertAlmostEqual(out["bits_per_byte"], round(nats / math.log(2) / 600, 6), places=6)

    def test_combine_empty_and_zero_scored_rows_are_none_not_zero_claim(self):
        for rows in ({}, {"x": {"tokens": 3, "bytes": 0, "loss": None, "scored_tokens": 0}},
                     {"x": {"tokens": 3, "bytes": 0, "loss": 0.0, "scored_tokens": 0}}):
            out = metrics.combine_per_file_metrics(rows)
            self.assertEqual(out["scored_tokens"], 0)
            self.assertIsNone(out["loss"])
            self.assertIsNone(out["perplexity"])
            self.assertIsNone(out["bits_per_byte"])


class ContaminationTests(unittest.TestCase):
    def _file(self, tmp: Path, name: str, data: bytes) -> tuple[Path, str]:
        p = tmp / name
        p.write_bytes(data)
        return p, hashlib.sha256(data).hexdigest()

    def test_missing_plan_is_unverified_not_contamination_free(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            p, digest = self._file(tmp, "held.txt", b"held out text")
            plan, err = integrity.load_training_plan(tmp / "local_plan.json")
            rep = integrity.contamination_report({p.name: digest}, plan, err)
            self.assertEqual(rep["status"], "UNVERIFIED_MISSING_PROVENANCE")
            self.assertFalse(rep["checked"])
            self.assertFalse(rep["release_grade"])

    def test_malformed_plan_is_unverified(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            p, digest = self._file(tmp, "held.txt", b"held")
            for body in ("{bad json", "[]", json.dumps({"sources": []}),
                         json.dumps({"sources": [{"path": "x"}]}),
                         json.dumps({"sources": [{"sha256": "not-a-sha"}]})):
                (tmp / "local_plan.json").write_text(body, encoding="utf-8")
                plan, err = integrity.load_training_plan(tmp / "local_plan.json")
                rep = integrity.contamination_report({p.name: digest}, plan, err)
                self.assertEqual(rep["status"], "UNVERIFIED_MISSING_PROVENANCE", body)
                self.assertFalse(rep["release_grade"])

    def test_renamed_duplicate_is_detected_by_content_digest(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            data = b"same content under two names"
            p, digest = self._file(tmp, "renamed_copy.txt", data)
            plan = {"sources": [{"path": "train/original_name.txt", "sha256": digest}], "excluded_files": []}
            rep = integrity.contamination_report({p.name: digest}, plan)
            self.assertEqual(rep["status"], "OVERLAP_DETECTED")
            self.assertFalse(rep["release_grade"])
            self.assertEqual(rep["overlaps"], ["renamed_copy.txt"])
            self.assertEqual(rep["method"], "exact_content_sha256")
            self.assertIn("near_duplicate_check", rep)

    def test_valid_disjoint_plan_is_verified_disjoint(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            p, digest = self._file(tmp, "held.txt", b"held text")
            other = hashlib.sha256(b"train text").hexdigest()
            plan = {"sources": [{"path": "train.txt", "sha256": other}], "excluded_files": ["held.txt"]}
            rep = integrity.contamination_report({p.name: digest}, plan)
            self.assertEqual(rep["status"], "VERIFIED_DISJOINT")
            self.assertTrue(rep["checked"])
            self.assertTrue(rep["release_grade"])
            self.assertEqual(rep["overlaps"], [])
            # Loader accepts the valid in-memory plan when written to disk.
            (tmp / "local_plan.json").write_text(json.dumps(plan), encoding="utf-8")
            loaded, err = integrity.load_training_plan(tmp / "local_plan.json")
            self.assertIsNone(err)
            self.assertEqual(loaded["sources"][0]["sha256"], other)


if __name__ == "__main__":
    unittest.main()
