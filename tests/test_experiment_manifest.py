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
        self.assertTrue(manifest_mod.validate_experiment_manifest(m)["valid"])
        m = manifest_mod.synthetic_example()
        m["sft_selection"]["extra"] = True
        self.assertFalse(manifest_mod.validate_experiment_manifest(m)["valid"])


if __name__ == "__main__":
    unittest.main()
