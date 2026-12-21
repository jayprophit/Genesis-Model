"""Pure-stdlib tests for explicit SFT selection, manifests and split exclusion."""
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("genesis_sft_selection_test", ROOT / "genesis_model" / "sft_selection.py")
sft = importlib.util.module_from_spec(_SPEC)
import sys
sys.modules[_SPEC.name] = sft
_SPEC.loader.exec_module(sft)


def _record(i: int) -> dict:
    return {
        "messages": [
            {"role": "system", "content": "You are Genesis."},
            {"role": "user", "content": f"compute {i}"},
            {"role": "assistant", "content": f"answer {i}"},
        ],
        "tools": [],
    }


def _write_jsonl(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(r) for r in rows) + "\n"
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _setup(tmp: Path):
    root = tmp / "repo"
    train = root / "data" / "sft" / "balanced_v1" / "train.jsonl"
    dev = root / "data" / "sft" / "balanced_v1" / "dev.jsonl"
    train_sha = _write_jsonl(train, [_record(0), _record(1)])
    dev_sha = _write_jsonl(dev, [_record(2)])
    manifest = root / "data" / "sft" / "balanced_v1" / "manifest.json"
    manifest.write_text(json.dumps({
        "schema": "balanced-sft-manifest/v1",
        "files": {
            "train.jsonl": {"sha256": train_sha, "records": 2, "split": "train"},
            "dev.jsonl": {"sha256": dev_sha, "records": 1, "split": "dev"},
        },
        "records_total": 3,
    }), encoding="utf-8")
    return root, train, dev, manifest


class SFTSelectionTests(unittest.TestCase):
    def test_explicit_valid_selection_verifies_sha_manifest_and_records(self):
        with tempfile.TemporaryDirectory() as td:
            root, train, dev, manifest = _setup(Path(td))
            report = sft.validate_sft_selection([train], manifest, root=root)
            self.assertEqual(report["mode"], "explicit")
            self.assertEqual(report["total_records"], 2)
            self.assertEqual(report["paths"][0]["sha256"], hashlib.sha256(train.read_bytes()).hexdigest())
            self.assertEqual(report["manifest_sha256"], hashlib.sha256(manifest.read_bytes()).hexdigest())
            self.assertTrue(report["training_eval_exclusion_verified"])
            self.assertEqual(report["paths"][0]["split"], "train")

    def test_missing_path_manifest_and_hash_or_count_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            root, train, dev, manifest = _setup(Path(td))
            with self.assertRaises(sft.SFTValidationError):
                sft.validate_sft_selection([root / "missing.jsonl"], manifest, root=root)
            with self.assertRaises(sft.SFTValidationError):
                sft.validate_sft_selection([train], root / "missing_manifest.json", root=root)
            m = json.loads(manifest.read_text())
            m["files"]["train.jsonl"]["sha256"] = "0" * 64
            manifest.write_text(json.dumps(m), encoding="utf-8")
            with self.assertRaises(sft.SFTValidationError):
                sft.validate_sft_selection([train], manifest, root=root)
            m = json.loads(manifest.read_text())
            m["files"]["train.jsonl"]["sha256"] = hashlib.sha256(train.read_bytes()).hexdigest()
            m["files"]["train.jsonl"]["records"] = 3
            manifest.write_text(json.dumps(m), encoding="utf-8")
            with self.assertRaises(sft.SFTValidationError):
                sft.validate_sft_selection([train], manifest, root=root)

    def test_malformed_records_and_manifest_counts_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root, train, dev, manifest = _setup(Path(td))
            train.write_text('{"messages": []}\n', encoding="utf-8")
            m = json.loads(manifest.read_text())
            m["files"]["train.jsonl"] = {
                "sha256": hashlib.sha256(train.read_bytes()).hexdigest(), "records": 1,
            }
            manifest.write_text(json.dumps(m), encoding="utf-8")
            with self.assertRaises(sft.SFTValidationError):
                sft.validate_sft_selection([train], manifest, root=root)
            m = json.loads(manifest.read_text()); m["records_total"] = 999
            manifest.write_text(json.dumps(m), encoding="utf-8")
            with self.assertRaises(sft.SFTValidationError):
                sft.validate_sft_selection([train], manifest, root=root)

    def test_refuses_dev_test_and_eval_paths(self):
        with tempfile.TemporaryDirectory() as td:
            root, train, dev, manifest = _setup(Path(td))
            with self.assertRaises(sft.SFTValidationError):
                sft.validate_sft_selection([dev], manifest, root=root)
            # A manifest entry that declares split=dev must also fail.
            m = json.loads(manifest.read_text())
            m["files"]["train.jsonl"]["split"] = "dev"
            manifest.write_text(json.dumps(m), encoding="utf-8")
            with self.assertRaises(sft.SFTValidationError):
                sft.validate_sft_selection([train], manifest, root=root)
            eval_path = root / "data" / "eval" / "tool_use_v1_dev.jsonl"
            eval_path.parent.mkdir(parents=True, exist_ok=True)
            eval_path.write_text(json.dumps(_record(9)) + "\n", encoding="utf-8")
            with self.assertRaises(sft.SFTValidationError):
                sft.validate_sft_selection([eval_path], manifest, root=root)

    def test_resolve_mode_rules_and_contradictions(self):
        with tempfile.TemporaryDirectory() as td:
            root, train, dev, manifest = _setup(Path(td))
            none = sft.resolve_training_sft_selection(no_sft=True, sft_paths=None, sft_manifest=None, root=root)
            self.assertEqual(none["mode"], "none")
            self.assertEqual(none["effective_weight"], 0.0)
            with self.assertRaises(sft.SFTValidationError):
                sft.resolve_training_sft_selection(no_sft=True, sft_paths=[train], sft_manifest=manifest, root=root)
            with self.assertRaises(sft.SFTValidationError):
                sft.resolve_training_sft_selection(no_sft=False, sft_paths=None, sft_manifest=None, root=root)
            with self.assertRaises(sft.SFTValidationError):
                sft.resolve_training_sft_selection(no_sft=False, sft_paths=[train], sft_manifest=None, root=root)
            with self.assertRaises(sft.SFTValidationError):
                sft.resolve_training_sft_selection(no_sft=False, sft_paths=[train], sft_manifest=manifest, effective_weight=0.0, root=root)
            explicit = sft.resolve_training_sft_selection(no_sft=False, sft_paths=[train], sft_manifest=manifest, root=root)
            self.assertEqual(explicit["mode"], "explicit")
            self.assertEqual(explicit["effective_weight"], sft.DEFAULT_EXPLICIT_SFT_WEIGHT)
            self.assertEqual(explicit["total_records"], 2)


if __name__ == "__main__":
    unittest.main()
