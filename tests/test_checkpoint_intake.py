"""Pure-stdlib tests for checkpoint intake states and structural validation."""
import hashlib
import importlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_modules():
    if "genesis_model" not in sys.modules:
        pkg = types.ModuleType("genesis_model")
        pkg.__path__ = [str(ROOT / "genesis_model")]
        sys.modules["genesis_model"] = pkg
    intake = importlib.import_module("genesis_model.checkpoint_intake")
    config = importlib.import_module("genesis_model.config")
    tokenizer = importlib.import_module("genesis_model.tokenizer")
    return intake, config, tokenizer


intake, config_mod, tokenizer_mod = _load_modules()


def _valid_payload():
    tok = tokenizer_mod.Tokenizer.train(["abc abc abc abc", "hello hello"], vocab_size=280)
    cfg = config_mod.ModelConfig(
        vocab_size=tok.vocab_size, d_model=32, n_layers=1, n_heads=2,
        n_kv_heads=1, d_ff=64, max_seq_len=32, vision=None,
    )
    return {
        "format_version": 1,
        "config": cfg.to_dict(),
        "tokenizer": tok.to_dict(),
        "state_dict": {"weight": object()},
        "meta": {
            "name": "genesis",
            "version": "0.1.0",
            "created_at": 0.0,
            "steps": 0,
            "tokens_seen": 0,
            "corpus_sha256": "",
            "training_plan_sha256": "",
            "training_history": [],
            "notes": "",
        },
    }


class CheckpointIntakeTests(unittest.TestCase):
    def test_inventory_hash_only_missing_and_not_file(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            p = tmp / "candidate.bin"
            p.write_bytes(b"not a checkpoint")
            inv = intake.inventory_checkpoint(p)
            self.assertEqual(inv["status"], "HASH_ONLY")
            self.assertFalse(inv["torch_used"])
            self.assertFalse(inv["deserialized"])
            self.assertEqual(inv["size_bytes"], len(b"not a checkpoint"))
            self.assertEqual(inv["sha256"], hashlib.sha256(b"not a checkpoint").hexdigest())
            missing = intake.inventory_checkpoint(tmp / "missing.pt")
            self.assertEqual(missing["status"], "NOT_VERIFIED")
            self.assertIsNone(missing["sha256"])
            directory = intake.inventory_checkpoint(tmp)
            self.assertEqual(directory["status"], "NOT_VERIFIED")

    def test_valid_synthetic_payload_structure_and_meta_compatibility(self):
        payload = _valid_payload()
        rep = intake.validate_checkpoint_payload(payload)
        self.assertTrue(rep["valid"], rep["errors"])
        self.assertEqual(rep["status"], "STRUCTURE_VALIDATED")
        self.assertEqual(rep["model_vocab_size"], rep["tokenizer_vocab_size"])
        self.assertFalse(rep["task"] == "release_grade")
        # Older metadata without training_plan_sha256 remains compatible.
        old = _valid_payload()
        old["meta"].pop("training_plan_sha256")
        rep_old = intake.validate_checkpoint_payload(old)
        self.assertTrue(rep_old["valid"], rep_old["errors"])
        self.assertEqual(rep_old["meta"]["training_plan_sha256"], "")

    def test_strict_format_config_tokenizer_and_metadata_errors(self):
        cases = []
        p = _valid_payload(); p["format_version"] = 2; cases.append(p)
        p = _valid_payload(); p["format_version"] = True; cases.append(p)
        p = _valid_payload(); p["config"]["vocab_size"] = p["config"]["vocab_size"] + 1; cases.append(p)
        p = _valid_payload(); p["config"]["unknown"] = 1; cases.append(p)
        p = _valid_payload(); p["config"].pop("d_model"); cases.append(p)
        p = _valid_payload(); p["tokenizer"]["version"] = 2; cases.append(p)
        p = _valid_payload(); p["tokenizer"]["merges"] = "bad"; cases.append(p)
        p = _valid_payload(); p["tokenizer"]["special_tokens"] = ["bad"]; cases.append(p)
        p = _valid_payload(); p["tokenizer"]["special_tokens"] = list(tokenizer_mod.SPECIAL_TOKENS)
        p["tokenizer"] = {**p["tokenizer"], "extra": 1}; cases.append(p)
        p = _valid_payload(); p["meta"].pop("steps"); cases.append(p)
        p = _valid_payload(); p["meta"]["steps"] = -1; cases.append(p)
        p = _valid_payload(); p["meta"]["created_at"] = float("nan"); cases.append(p)
        p = _valid_payload(); p["meta"]["corpus_sha256"] = "bad"; cases.append(p)
        p = _valid_payload(); p["meta"]["unknown"] = 1; cases.append(p)
        p = _valid_payload(); p["unknown_top"] = 1; cases.append(p)
        p = _valid_payload(); p["state_dict"] = {}; cases.append(p)
        for bad in cases:
            rep = intake.validate_checkpoint_payload(bad)
            self.assertFalse(rep["valid"], rep)
            self.assertEqual(rep["status"], "NOT_VERIFIED")
            self.assertTrue(rep["errors"])
        not_dict = intake.validate_checkpoint_payload([])
        self.assertFalse(not_dict["valid"])
        self.assertIn("mapping", " ".join(not_dict["errors"]))

    def test_distinct_intake_states(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "candidate.pt"
            p.write_bytes(b"abc")
            inv = intake.inventory_checkpoint(p)
            self.assertEqual(intake.classify_intake(inv)["status"], "HASH_ONLY")
            structure = intake.validate_checkpoint_payload(_valid_payload())
            self.assertEqual(intake.classify_intake(inv, structure)["status"], "STRUCTURE_VALIDATED")
            verified = {"checkpoint_binding": {"status": "VERIFIED", "verified": True}}
            cls = intake.classify_intake(inv, structure, verified)
            self.assertEqual(cls["status"], "PROVENANCE_BOUND")
            self.assertFalse(cls["release_grade"])
            mismatch = {"checkpoint_binding": {"status": "MISMATCH", "verified": False, "reason": "bad"}}
            self.assertEqual(intake.classify_intake(inv, structure, mismatch)["status"], "NOT_VERIFIED")
            self.assertEqual(intake.classify_intake(inv, structure, {"checkpoint_binding": {"status": "UNVERIFIED", "verified": False}})["status"], "STRUCTURE_VALIDATED")
            missing = intake.inventory_checkpoint(Path(td) / "missing.pt")
            self.assertEqual(intake.classify_intake(missing, structure)["status"], "NOT_VERIFIED")

    def test_cli_hash_only_and_size_limit_do_not_require_torch(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("checkpoint_intake_cli_test", ROOT / "scripts/checkpoint_intake.py")
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "synthetic.pt"
            p.write_bytes(b"abc")
            rep = cli.build_intake_report(p)
            self.assertEqual(rep["status"], "HASH_ONLY")
            self.assertFalse(rep["torch_used"])
            self.assertEqual(rep["inventory"]["sha256"], hashlib.sha256(b"abc").hexdigest())
            missing = cli.build_intake_report(Path(td) / "missing.pt")
            self.assertEqual(missing["status"], "NOT_VERIFIED")
            limited = cli.build_intake_report(p, inspect_structure=True, max_inspect_bytes=1)
            self.assertEqual(limited["status"], "NOT_VERIFIED")
            self.assertFalse(limited["torch_used"])


if __name__ == "__main__":
    unittest.main()
