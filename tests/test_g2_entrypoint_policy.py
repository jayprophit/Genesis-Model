"""Pure-stdlib tests for the always-closed G2 entrypoint authorization gate."""
import hashlib
import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("genesis_g2_entrypoint_test", ROOT / "genesis_model" / "g2_entrypoint.py")
gate = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = gate
_SPEC.loader.exec_module(gate)


class G2EntrypointPolicyTests(unittest.TestCase):
    def test_gate_is_unavailable_and_never_accepts_caller_approval(self):
        self.assertEqual(gate.AUTHORIZATION_STATUS, "UNAVAILABLE")
        self.assertEqual(gate.EXECUTION_BLOCKER, "TRUSTED_TRAINING_AUTHORIZATION_GATE_UNAVAILABLE")
        for claim in (None, "APPROVED", "APPROVED 43662791f1180a968a2a8c8e65a83e2dd45163e8de8cd18ea2231d7201638311"):
            with self.subTest(claim=claim):
                with self.assertRaises(gate.G2AuthorizationError) as ctx:
                    gate.require_g2_training_authorization(
                        "scripts/local_train.py", operation="test", caller_approval=claim,
                    )
                msg = str(ctx.exception)
                self.assertIn("refused before any output-file creation", msg)
                self.assertIn(gate.EXECUTION_BLOCKER, msg)
                if claim:
                    self.assertIn("caller-supplied approval/claim text was ignored", msg)

    def test_dry_run_report_is_deterministic_and_non_authorizing(self):
        kwargs = dict(
            corpus_files=["corpus/a.txt", "corpus/b.txt"],
            corpus_bytes=123,
            training_split_id="approved-train",
            sft_selection={"mode": "none", "effective_weight": 0.0},
            output_path="runs/temp",
            experiment_manifest_path="manifest.json",
        )
        a = gate.dry_run_report("scripts/local_train.py", **kwargs)
        b = gate.dry_run_report("scripts/local_train.py", **kwargs)
        self.assertEqual(a, b)
        self.assertEqual(a["status"], "DRY_RUN_VALIDATION_ONLY")
        self.assertEqual(a["authorization_status"], "UNAVAILABLE")
        self.assertFalse(a["authorization_effective"])
        self.assertFalse(a["files_written"])
        self.assertFalse(a["tokenizer_trained"])
        self.assertFalse(a["shard_created"])
        self.assertFalse(a["checkpoint_written"])
        self.assertFalse(a["training_started"])
        self.assertFalse(a["training_authorized"])
        self.assertEqual(a["corpus_file_count"], 2)
        self.assertNotIn("timestamp", a)


if __name__ == "__main__":
    unittest.main()
