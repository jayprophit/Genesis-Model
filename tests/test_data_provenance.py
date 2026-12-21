"""Pure-stdlib tests for G2 base-corpus/shard provenance and exclusion gate."""
import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("genesis_data_provenance_test", ROOT / "genesis_model" / "data_provenance.py")
dp = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = dp
_SPEC.loader.exec_module(dp)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _base_fixture(root: Path, *, mode="raw_corpus"):
    src_dir = root / "corpus"
    src_dir.mkdir(parents=True, exist_ok=True)
    src = src_dir / "book.txt"
    src.write_bytes(b"public-domain synthetic training text")
    tok = root / "tokenizer.json"
    tok.write_bytes(b"tokenizer-bytes")
    manifest = {
        "schema": dp.SCHEMA,
        "split_id": "approved-train",
        "split_role": "train",
        "tokenizer_sha256": _sha(tok.read_bytes()),
        "source_mode": mode,
        "sources": [{"path": "corpus/book.txt", "sha256": _sha(src.read_bytes()), "bytes": src.stat().st_size}],
        "synthetic_components": [],
        "evaluation_hashes": [],
        "excluded_files": [],
    }
    if mode == "shard":
        shard = root / "corpus.bin"
        shard.write_bytes(b"\x00" * 40)
        manifest["shard"] = {
            "sha256": _sha(shard.read_bytes()),
            "corpus_digest": dp.shard_corpus_digest(shard),
            "token_count": 10,
        }
    manifest_path = root / "data_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path, manifest, src, tok, (root / "corpus.bin" if mode == "shard" else None)


class DataProvenanceTests(unittest.TestCase):
    def test_raw_corpus_manifest_validates_hashes_split_and_tokenizer(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mp, _m, src, tok, _sh = _base_fixture(root)
            rep = dp.validate_training_data_manifest(
                mp, corpus_paths=[src], tokenizer_path=tok,
                training_split_id="approved-train", root=root,
            )
            self.assertTrue(rep["valid"])
            self.assertEqual(rep["source_mode"], "raw_corpus")
            self.assertEqual(rep["sources_verified"], 1)
            self.assertEqual(rep["split_role"], "train")
            self.assertEqual(rep["tokenizer_sha256"], _sha(tok.read_bytes()))
            self.assertTrue(rep["evaluation_exclusion_verified"])
            self.assertTrue(rep["source_provenance_verified"])

    def test_shard_manifest_validates_shard_digest_and_token_count(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mp, _m, _src, tok, sh = _base_fixture(root, mode="shard")
            rep = dp.validate_training_data_manifest(
                mp, shard_path=sh, tokenizer_path=tok,
                training_split_id="approved-train", root=root,
            )
            self.assertEqual(rep["source_mode"], "shard")
            self.assertEqual(rep["shard"]["token_count"], 10)
            self.assertEqual(rep["shard"]["sha256"], _sha(sh.read_bytes()))
            self.assertTrue(rep["source_provenance_verified"])

    def test_rejects_missing_mismatched_manifest_hash_or_tokenizer(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mp, m, src, tok, _sh = _base_fixture(root)
            with self.assertRaises(dp.DataProvenanceError):
                dp.validate_training_data_manifest(root / "missing.json", corpus_paths=[src], tokenizer_path=tok, root=root)
            # Source hash mismatch
            m2 = dict(m); m2["sources"] = [dict(m["sources"][0], sha256="0" * 64)]
            mp.write_text(json.dumps(m2), encoding="utf-8")
            with self.assertRaises(dp.DataProvenanceError):
                dp.validate_training_data_manifest(mp, corpus_paths=[src], tokenizer_path=tok, root=root)
            # Restore source, alter tokenizer hash
            m2 = dict(m); m2["tokenizer_sha256"] = "1" * 64
            mp.write_text(json.dumps(m2), encoding="utf-8")
            with self.assertRaises(dp.DataProvenanceError):
                dp.validate_training_data_manifest(mp, corpus_paths=[src], tokenizer_path=tok, root=root)
            # Missing tokenizer path
            mp.write_text(json.dumps(m), encoding="utf-8")
            with self.assertRaises(dp.DataProvenanceError):
                dp.validate_training_data_manifest(mp, corpus_paths=[src], tokenizer_path=None, root=root)
            # Missing source file
            src.unlink()
            with self.assertRaises(dp.DataProvenanceError):
                dp.validate_training_data_manifest(mp, corpus_paths=[src], tokenizer_path=tok, root=root)

    def test_rejects_manifest_shape_and_split_errors(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mp, m, src, tok, _sh = _base_fixture(root)
            bad = []
            bad.append({**m, "schema": "wrong"})
            bad.append({**m, "split_role": "evaluation"})
            bad.append({**m, "split_id": "eval-only"})
            bad.append({**m, "source_mode": "unknown"})
            bad.append({**m, "evaluation_hashes": ["bad"]})
            bad.append({**m, "synthetic_components": ["undeclared_component"]})
            bad.append({k: v for k, v in m.items() if k != "tokenizer_sha256"})
            bad.append({**m, "extra": 1})
            for item in bad:
                mp.write_text(json.dumps(item), encoding="utf-8")
                with self.subTest(item=item):
                    with self.assertRaises(dp.DataProvenanceError):
                        dp.validate_training_data_manifest(mp, corpus_paths=[src], tokenizer_path=tok, root=root)
            mp.write_text(json.dumps(m), encoding="utf-8")
            with self.assertRaises(dp.DataProvenanceError):
                dp.validate_training_data_manifest(mp, corpus_paths=[src], tokenizer_path=tok, training_split_id="other", root=root)

    def test_rejects_evaluation_contamination_paths_and_hashes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mp, m, src, tok, _sh = _base_fixture(root)
            eval_file = root / "data" / "eval" / "tool_use_v1_dev.jsonl"
            eval_file.parent.mkdir(parents=True, exist_ok=True)
            eval_file.write_text("{}", encoding="utf-8")
            m_eval_path = dict(m)
            m_eval_path["sources"] = [{"path": "data/eval/tool_use_v1_dev.jsonl",
                                       "sha256": _sha(eval_file.read_bytes()), "bytes": eval_file.stat().st_size}]
            mp.write_text(json.dumps(m_eval_path), encoding="utf-8")
            with self.assertRaises(dp.DataProvenanceError):
                dp.validate_training_data_manifest(mp, corpus_paths=[eval_file], tokenizer_path=tok, root=root)
            # Same content hash declared as evaluation hash is contamination even under a training filename.
            m_eval_hash = dict(m)
            m_eval_hash["evaluation_hashes"] = [m["sources"][0]["sha256"]]
            mp.write_text(json.dumps(m_eval_hash), encoding="utf-8")
            with self.assertRaises(dp.DataProvenanceError):
                dp.validate_training_data_manifest(mp, corpus_paths=[src], tokenizer_path=tok, root=root)
            # Excluded held-out file overlap
            m_excluded = dict(m)
            m_excluded["excluded_files"] = [m["sources"][0]["path"]]
            mp.write_text(json.dumps(m_excluded), encoding="utf-8")
            with self.assertRaises(dp.DataProvenanceError):
                dp.validate_training_data_manifest(mp, corpus_paths=[src], tokenizer_path=tok, root=root)

    def test_rejects_shard_mismatch_and_raw_corpus_selection_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mp, m, src, tok, sh = _base_fixture(root, mode="shard")
            rep = dp.validate_training_data_manifest(mp, shard_path=sh, tokenizer_path=tok, root=root)
            self.assertTrue(rep["valid"])
            with self.assertRaises(dp.DataProvenanceError):
                dp.validate_training_data_manifest(mp, shard_path=sh, corpus_paths=[src], tokenizer_path=tok, root=root)
            sh.write_bytes(b"\x00" * 44)
            with self.assertRaises(dp.DataProvenanceError):
                dp.validate_training_data_manifest(mp, shard_path=sh, tokenizer_path=tok, root=root)
            # Raw corpus: extra undeclared source refused.
            mp2, m2, src2, tok2, _ = _base_fixture(root / "raw")
            extra = root / "raw" / "corpus" / "extra.txt"
            extra.write_bytes(b"extra")
            rep2 = dp.validate_training_data_manifest(mp2, corpus_paths=[src2], tokenizer_path=tok2, root=root / "raw")
            self.assertTrue(rep2["valid"])
            with self.assertRaises(dp.DataProvenanceError):
                dp.validate_training_data_manifest(mp2, corpus_paths=[src2, extra], tokenizer_path=tok2, root=root / "raw")
            with self.assertRaises(dp.DataProvenanceError):
                dp.validate_training_data_manifest(mp2, corpus_paths=None, tokenizer_path=tok2, root=root / "raw")

    def test_synthetic_vision_captions_must_be_explicit_and_declared(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mp, m, src, tok, _sh = _base_fixture(root)
            with self.assertRaises(dp.DataProvenanceError):
                dp.validate_training_data_manifest(
                    mp, corpus_paths=[src], tokenizer_path=tok, root=root,
                    model_has_vision=True, vision_weight=0.5,
                    allow_synthetic_vision_captions=False,
                )
            with self.assertRaises(dp.DataProvenanceError):
                dp.validate_training_data_manifest(
                    mp, corpus_paths=[src], tokenizer_path=tok, root=root,
                    model_has_vision=True, vision_weight=0.5,
                    allow_synthetic_vision_captions=True,
                )
            m2 = dict(m); m2["synthetic_components"] = ["synthetic_vision_captions"]
            mp.write_text(json.dumps(m2), encoding="utf-8")
            rep = dp.validate_training_data_manifest(
                mp, corpus_paths=[src], tokenizer_path=tok, root=root,
                model_has_vision=True, vision_weight=0.5,
                allow_synthetic_vision_captions=True,
            )
            self.assertEqual(rep["synthetic_components"], ["synthetic_vision_captions"])


if __name__ == "__main__":
    unittest.main()
