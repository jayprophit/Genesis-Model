"""Pure-stdlib negative and trust-boundary tests for genesis-inference-evidence/v1."""
import copy
import hashlib
import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("genesis_inference_evidence_test", ROOT / "genesis_model" / "inference_evidence.py")
ev = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = ev
_SPEC.loader.exec_module(ev)

CHECKPOINT = "a" * 64
TOKENIZER = "b" * 64
EVAL_SET = "c" * 64
CASE_ID = "TEV-DEV-001"
OUTPUT = ' <|tool_call|>{"name":"calculator","arguments":{"expression":"2+2"}}<|/tool_call|>'
OUTPUT_SHA = hashlib.sha256(OUTPUT.encode("utf-8")).hexdigest()


def _record():
    return {
        "schema": ev.SCHEMA,
        "evidence_id": "EVID-SYNTHETIC-001",
        "evidence_version": 1,
        "checkpoint_sha256": CHECKPOINT,
        "tokenizer_sha256": TOKENIZER,
        "evaluation_set_sha256": EVAL_SET,
        "case_id": CASE_ID,
        "output_source": "model_generated",
        "output_sha256": OUTPUT_SHA,
        "artifact_path": "results/outputs.jsonl",
        "decoding": {
            "temperature": 0.0, "top_k": None, "top_p": None,
            "max_new_tokens": 96, "seed": 42,
        },
        "runtime_claim": {
            "device": "cpu", "steps_executed": 1,
            "started_at": "synthetic-start", "completed_at": "synthetic-end",
            "timed_out": False, "duration_seconds": 0.1,
        },
    }


def _validate(record, **kw):
    args = dict(
        expected_checkpoint_sha256=CHECKPOINT,
        expected_tokenizer_sha256=TOKENIZER,
        expected_evaluation_set_sha256=EVAL_SET,
        expected_case_id=CASE_ID,
        expected_output_sha256=OUTPUT_SHA,
    )
    args.update(kw)
    return ev.validate_inference_evidence(record, **args)


class InferenceEvidenceTests(unittest.TestCase):
    def test_hash_consistent_record_is_still_not_authenticated(self):
        rep = _validate(_record(), output_text=OUTPUT)
        self.assertTrue(rep["valid"], rep["errors"])
        self.assertTrue(rep["structural_valid"])
        self.assertTrue(rep["hash_consistent"])
        self.assertEqual(rep["authentication_status"], "AUTHENTICATION_UNAVAILABLE")
        self.assertFalse(rep["authenticated"])
        self.assertFalse(rep["independently_verified"])
        self.assertFalse(rep["release_grade"])
        self.assertFalse(rep["runtime_claims_verified"])
        self.assertFalse(rep["tool_execution_observed"])
        self.assertEqual(rep["evidence_manifest_id"], "EVID-SYNTHETIC-001")
        self.assertEqual(rep["evidence_version"], 1)
        self.assertEqual(rep["trust_boundaries"]["release_grade"], False)

    def test_altered_output_and_mismatched_hashes_fail_consistency(self):
        rep = _validate(_record(), output_text=OUTPUT + " altered")
        self.assertFalse(rep["valid"])
        self.assertTrue(rep["structural_valid"])
        self.assertFalse(rep["hash_consistent"])
        self.assertTrue(any("output_sha256 mismatch" in e for e in rep["errors"]))
        self.assertFalse(rep["release_grade"])
        for field, kw in (
            ("checkpoint_sha256", {"expected_checkpoint_sha256": "d" * 64}),
            ("tokenizer_sha256", {"expected_tokenizer_sha256": "d" * 64}),
            ("evaluation_set_sha256", {"expected_evaluation_set_sha256": "d" * 64}),
            ("case_id", {"expected_case_id": "TEV-DEV-002"}),
            ("output_sha256", {"expected_output_sha256": "d" * 64}),
        ):
            with self.subTest(field=field):
                r = _record(); r[field] = "d" * 64 if field.endswith("sha256") else "TEV-DEV-002"
                if field.endswith("sha256"):
                    r[field] = "e" * 64
                rep = _validate(r)
                self.assertFalse(rep["hash_consistent"])
                self.assertFalse(rep["valid"])
        # Output text and expected hash disagree.
        rep = _validate(_record(), output_text=OUTPUT + "x")
        self.assertFalse(rep["hash_consistent"])
        # No expected output identity supplied.
        rep = _validate(_record(), expected_output_sha256=None)
        self.assertFalse(rep["hash_consistent"])

    def test_missing_malformed_evidence_and_unknown_forged_claims(self):
        for bad in (None, [], {}, {"schema": ev.SCHEMA}):
            rep = _validate(bad)
            self.assertFalse(rep["valid"])
            self.assertFalse(rep["authenticated"])
            self.assertFalse(rep["release_grade"])
        for extra in (
            {"authenticated": True},
            {"independently_verified": True},
            {"release_grade": True},
            {"signature": "forged"},
            {"reviewer_role": "independent"},
            {"checkpoint_id": "claimed"},
        ):
            r = _record(); r.update(extra)
            rep = _validate(r)
            self.assertFalse(rep["structural_valid"])
            self.assertFalse(rep["valid"])
            self.assertIn("unknown/forged fields", " ".join(rep["errors"]))
            self.assertFalse(rep["authenticated"])
            self.assertFalse(rep["independently_verified"])
            self.assertFalse(rep["release_grade"])
        r = _record(); r["schema"] = "wrong/v0"
        self.assertFalse(_validate(r)["structural_valid"])
        r = _record(); r["evidence_version"] = 2
        self.assertFalse(_validate(r)["structural_valid"])
        r = _record(); r["output_source"] = "authenticated_model"
        self.assertFalse(_validate(r)["structural_valid"])
        r = _record(); r["decoding"]["temperature"] = float("nan")
        self.assertFalse(_validate(r)["structural_valid"])
        r = _record(); r["runtime_claim"]["timed_out"] = "no"
        self.assertFalse(_validate(r)["structural_valid"])

    def test_path_manipulation_is_rejected(self):
        for bad in (
            "../secret.jsonl",
            "results/../../secret.jsonl",
            "/etc/passwd",
            "\\windows\\system32\\file",
            "C:\\Users\\owner\\outputs.jsonl",
            "results//output.jsonl",
            "results/./output.jsonl",
            "results/output.jsonl\x00.txt",
            "",
        ):
            r = _record(); r["artifact_path"] = bad
            rep = _validate(r)
            self.assertFalse(rep["structural_valid"], bad)
            self.assertFalse(rep["valid"])

    def test_output_source_claim_never_authenticates(self):
        for source in ("model_generated", "recorded_user_supplied", "synthetic_fixture"):
            r = _record(); r["output_source"] = source
            rep = _validate(r)
            self.assertTrue(rep["valid"])
            self.assertEqual(rep["authentication_status"], "AUTHENTICATION_UNAVAILABLE")
            self.assertFalse(rep["authenticated"])
            self.assertFalse(rep["independently_verified"])
            self.assertFalse(rep["runtime_claims_verified"])
            self.assertFalse(rep["release_grade"])


if __name__ == "__main__":
    unittest.main()
