"""Pure-stdlib tests for deterministic genesis-experiment-manifest/v1 dry runs."""
import copy
import importlib
import json
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_module():
    if "genesis_model" not in sys.modules:
        pkg = types.ModuleType("genesis_model")
        pkg.__path__ = [str(ROOT / "genesis_model")]
        sys.modules["genesis_model"] = pkg
    return importlib.import_module("genesis_model.experiment_manifest")


manifest_mod = _load_module()


class ExperimentManifestTests(unittest.TestCase):
    def test_synthetic_valid_manifest_is_valid_and_never_authorizes(self):
        m = manifest_mod.synthetic_example()
        rep = manifest_mod.validate_experiment_manifest(m)
        self.assertTrue(rep["valid"], rep["errors"])
        self.assertFalse(rep["training_authorized"])
        self.assertFalse(rep["training_started"])
        self.assertIsNone(rep["runtime_observations"])
        # Even a caller-claimed APPROVED status is not effective authorization.
        approved = copy.deepcopy(m)
        approved["authorization"]["status"] = "APPROVED"
        dry = manifest_mod.deterministic_dry_run(approved)
        self.assertTrue(dry["valid"], dry["errors"])
        self.assertEqual(dry["authorization_claim_status"], "APPROVED")
        self.assertFalse(dry["authorization_effective"])
        self.assertFalse(dry["training_authorized"])
        self.assertFalse(dry["training_started"])
        self.assertIsNone(dry["runtime_observations"])

    def test_dry_run_is_deterministic_and_has_no_clock_or_random_fields(self):
        m = manifest_mod.synthetic_example()
        a = manifest_mod.deterministic_dry_run(m)
        b = manifest_mod.deterministic_dry_run(copy.deepcopy(m))
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))
        self.assertEqual(a["manifest_sha256"], b["manifest_sha256"])
        self.assertEqual(len(a["manifest_sha256"]), 64)
        self.assertTrue(a["dry_run"])
        self.assertNotIn("started_at", a)
        self.assertNotIn("timestamp", a)
        self.assertNotIn("runtime", a)

    def test_rejects_runtime_observations_and_unknown_fields_in_manifest(self):
        m = manifest_mod.synthetic_example()
        m["runtime_observations"] = {"loss": 1.0}
        rep = manifest_mod.validate_experiment_manifest(m)
        self.assertFalse(rep["valid"])
        self.assertIn("unknown fields", " ".join(rep["errors"]))
        m2 = manifest_mod.synthetic_example()
        m2["started_at"] = "2026-12-20T00:00:00Z"
        self.assertFalse(manifest_mod.validate_experiment_manifest(m2)["valid"])

    def test_rejects_missing_and_invalid_budget_split_schema_fields(self):
        mutations = [
            lambda m: m.pop("experiment_id"),
            lambda m: m.__setitem__("schema", "genesis-experiment-manifest/v0"),
            lambda m: m.__setitem__("experiment_id", "../bad"),
            lambda m: m.__setitem__("source_commit", "short"),
            lambda m: m["starting_point"].__setitem__("mode", "fresh_baseline") or m["starting_point"].__setitem__("base_checkpoint", {"sha256": "a" * 64, "path": "x"}),
            lambda m: m.__setitem__("starting_point", {"mode": "historical_resume", "base_checkpoint": None}),
            lambda m: m["model_config"].__setitem__("d_model", 0),
            lambda m: m["model_config"].__setitem__("unknown", 1),
            lambda m: m.__setitem__("tokenizer_sha256", "bad"),
            lambda m: m.__setitem__("corpus_manifest_sha256", "bad"),
            lambda m: m["sft_selection"]["paths"][0].__setitem__("path", "data/eval/tool_use_v1_dev.jsonl"),
            lambda m: m["sft_selection"]["paths"][0].__setitem__("path", "data/sft/balanced_v1/dev.jsonl"),
            lambda m: m["sft_selection"].__setitem__("total_records", 999),
            lambda m: m.pop("sft_weight"),
            lambda m: m.__setitem__("sft_weight", -0.1),
            lambda m: m.__setitem__("sft_weight", 0.0),
            lambda m: m.__setitem__("sft_weight", float("nan")),
            lambda m: m["splits"].__setitem__("dev", m["splits"]["train"]),
            lambda m: m.__setitem__("random_seed", -1),
            lambda m: m["budget"].__setitem__("max_steps", 0),
            lambda m: m["budget"].__setitem__("max_tokens", 0),
            lambda m: m["budget"].__setitem__("max_wall_clock_seconds", float("nan")),
            lambda m: m.__setitem__("output_root", ""),
            lambda m: m.__setitem__("stop_conditions", []),
            lambda m: m.__setitem__("rollback_reference", ""),
            lambda m: m["evaluation_protocol"].__setitem__("metric_version", "old-char-count"),
            lambda m: m["evaluation_protocol"].__setitem__("sealed_set_sha256", "bad"),
            lambda m: m["authorization"].__setitem__("status", "MAYBE"),
            lambda m: m.__setitem__("authorization_evidence", {"signature": "forged"}),
        ]
        for i, mutate in enumerate(mutations):
            m = manifest_mod.synthetic_example()
            mutate(m)
            with self.subTest(i=i):
                rep = manifest_mod.validate_experiment_manifest(m)
                self.assertFalse(rep["valid"], rep)
                self.assertFalse(rep["training_authorized"])
                dry = manifest_mod.deterministic_dry_run(m)
                self.assertFalse(dry["training_authorized"])
                self.assertFalse(dry["training_started"])

    def test_sft_none_mode_valid_but_explicit_errors(self):
        m = manifest_mod.synthetic_example()
        m["sft_selection"] = {"mode": "none"}
        m["sft_weight"] = 0.0
        self.assertTrue(manifest_mod.validate_experiment_manifest(m)["valid"])
        m = manifest_mod.synthetic_example()
        m["sft_selection"]["extra"] = True
        self.assertFalse(manifest_mod.validate_experiment_manifest(m)["valid"])

    def _request(self, m):
        return {
            "source_commit": m["source_commit"],
            "model_preset": m["model_preset"],
            "model_config": copy.deepcopy(m["model_config"]),
            "tokenizer_sha256": m["tokenizer_sha256"],
            "corpus_manifest_sha256": m["corpus_manifest_sha256"],
            "starting_point": copy.deepcopy(m["starting_point"]),
            "training_split_id": m["splits"]["train"],
            "sft_selection": copy.deepcopy(m["sft_selection"]),
            "sft_weight": m["sft_weight"],
            "checkpoint_root": m["checkpoint_root"],
            "output_root": m["output_root"],
            "max_steps": m["budget"]["max_steps"],
            "max_tokens": m["budget"]["max_tokens"],
            "max_wall_clock_seconds": m["budget"]["max_wall_clock_seconds"],
        }

    def test_consistent_request_still_has_no_effective_training_authorization(self):
        m = manifest_mod.synthetic_example()
        m["authorization"]["status"] = "APPROVED"
        rep = manifest_mod.validate_training_request_against_manifest(m, self._request(m))
        self.assertTrue(rep["valid_manifest"])
        self.assertTrue(rep["consistent"], rep["errors"])
        self.assertEqual(rep["authorization_claim_status"], "APPROVED")
        self.assertFalse(rep["authorization_effective"])
        self.assertTrue(rep["execution_blocked"])
        self.assertEqual(rep["execution_blocker"], "TRUSTED_TRAINING_AUTHORIZATION_GATE_UNAVAILABLE")
        self.assertFalse(rep["training_authorized"])
        self.assertFalse(rep["training_started"])

    def test_manifest_to_entrypoint_disagreements_are_rejected(self):
        m = manifest_mod.synthetic_example()
        base = self._request(m)
        mutations = [
            lambda r: r.__setitem__("source_commit", "0" * 40),
            lambda r: r.__setitem__("model_preset", "other"),
            lambda r: r["model_config"].__setitem__("d_model", 256),
            lambda r: r.__setitem__("tokenizer_sha256", "d" * 64),
            lambda r: r.__setitem__("corpus_manifest_sha256", "d" * 64),
            lambda r: r.__setitem__("starting_point", {"mode": "historical_resume", "base_checkpoint": {"sha256": "d" * 64, "path": "claimed.pt"}}),
            lambda r: r.__setitem__("training_split_id", "dev"),
            lambda r: r["sft_selection"].__setitem__("mode", "none"),
            lambda r: r["sft_selection"].__setitem__("manifest_sha256", "d" * 64),
            lambda r: r["sft_selection"].__setitem__("total_records", 117),
            lambda r: r["sft_selection"]["paths"][0].__setitem__("sha256", "d" * 64),
            lambda r: r["sft_selection"]["paths"][0].__setitem__("records", 117),
            lambda r: r.__setitem__("sft_weight", 0.1),
            lambda r: r.__setitem__("checkpoint_root", "other/root"),
            lambda r: r.__setitem__("output_root", "other/root"),
            lambda r: r.__setitem__("max_steps", m["budget"]["max_steps"] + 1),
            lambda r: r.__setitem__("max_tokens", m["budget"]["max_tokens"] + 1),
            lambda r: r.__setitem__("max_wall_clock_seconds", m["budget"]["max_wall_clock_seconds"] + 1),
            lambda r: r.__setitem__("max_steps", 0),
        ]
        for i, mutate in enumerate(mutations):
            req = copy.deepcopy(base)
            mutate(req)
            with self.subTest(i=i):
                rep = manifest_mod.validate_training_request_against_manifest(m, req)
                self.assertFalse(rep["consistent"])
                self.assertTrue(rep["errors"])
                self.assertTrue(rep["execution_blocked"])
                self.assertFalse(rep["training_authorized"])
        req = copy.deepcopy(base); req["unknown"] = 1
        self.assertFalse(manifest_mod.validate_training_request_against_manifest(m, req)["consistent"])
        req = copy.deepcopy(base); req.pop("source_commit")
        self.assertFalse(manifest_mod.validate_training_request_against_manifest(m, req)["consistent"])
        # Invalid manifest never becomes consistent.
        bad = copy.deepcopy(m); bad["schema"] = "wrong"
        rep = manifest_mod.validate_training_request_against_manifest(bad, base)
        self.assertFalse(rep["valid_manifest"])
        self.assertFalse(rep["consistent"])
        self.assertTrue(rep["execution_blocked"])


if __name__ == "__main__":
    unittest.main()
