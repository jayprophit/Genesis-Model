"""CPU PyTorch tests for explicit/no-SFT training guards (no real training run)."""
import hashlib
import json
from pathlib import Path

import pytest

from genesis_model.config import ModelConfig
from genesis_model.experiment_manifest import synthetic_example as synthetic_experiment_manifest
from genesis_model.tokenizer import Tokenizer
from genesis_model.train import TrainConfig, train

ROOT = Path(__file__).resolve().parents[1]


def _model_config():
    return ModelConfig(
        vocab_size=300, d_model=32, n_layers=1, n_heads=2, n_kv_heads=1,
        d_ff=64, max_seq_len=16, vision=None,
    )


def test_positive_sft_weight_without_explicit_selection_rejected(tmp_path):
    out = tmp_path / "should_not_exist"
    config = TrainConfig(
        steps=1, batch_size=1, seq_len=8, sft_weight=0.5,
        out_dir=str(out), device="cpu", model=_model_config(),
    )
    with pytest.raises(ValueError, match="positive sft_weight requires explicit"):
        train(config)
    assert not out.exists()


def test_explicit_sft_paths_conflicting_weight_or_missing_manifest_rejected(tmp_path):
    path = ROOT / "data/sft/balanced_v1/train.jsonl"
    manifest = ROOT / "data/sft/balanced_v1/manifest.json"
    out = tmp_path / "never"
    base = dict(steps=1, batch_size=1, seq_len=8, out_dir=str(out), device="cpu", model=_model_config())
    with pytest.raises(ValueError, match="contradictory SFT settings"):
        train(TrainConfig(**base, sft_weight=0.0), sft_paths=[path], sft_manifest=manifest)
    with pytest.raises(ValueError, match="explicit SFT manifest required"):
        train(TrainConfig(**base, sft_weight=0.5), sft_paths=[path])
    with pytest.raises(ValueError, match="contradictory SFT settings"):
        train(TrainConfig(**base, sft_weight=0.0), sft_manifest=manifest)
    assert not out.exists()


def test_eval_path_is_refused_as_training_sft(tmp_path):
    config = TrainConfig(
        steps=1, batch_size=1, seq_len=8, sft_weight=0.5,
        out_dir=str(tmp_path / "never"), device="cpu", model=_model_config(),
        sft_manifest_path=str(ROOT / "data/sft/balanced_v1/manifest.json"),
    )
    with pytest.raises(ValueError, match="refusing data/eval"):
        train(config, sft_paths=[ROOT / "data/eval/tool_use_v1_dev.jsonl"])
    assert not (tmp_path / "never").exists()


def test_g2_default_requires_explicit_data_manifest_before_side_effects(tmp_path):
    out = tmp_path / "g2_no_data"
    config = TrainConfig(
        steps=1, batch_size=1, seq_len=8, sft_weight=0.0,
        out_dir=str(out), device="cpu", model=_model_config(),
    )
    with pytest.raises(ValueError, match="explicit data_manifest_path"):
        train(config)
    assert not out.exists()


def test_g2_requires_explicit_corpus_or_shard_manifest(tmp_path):
    out = tmp_path / "g2_no_corpus"
    config = TrainConfig(
        steps=1, batch_size=1, seq_len=8, sft_weight=0.0,
        out_dir=str(out), device="cpu", model=_model_config(),
        data_manifest_path="ignored-until-corpus-check.json",
        training_split_id="approved-train",
    )
    with pytest.raises(ValueError, match="requires explicit corpus_paths or shard_path"):
        train(config)
    assert not out.exists()


def test_fixture_mode_is_explicitly_classified_not_g2_evidence(tmp_path):
    out = tmp_path / "fixture"
    config = TrainConfig(
        steps=1, batch_size=1, seq_len=8, lr=1e-3, warmup_steps=0,
        log_every=1, sft_weight=0.0, vision_weight=0.0, training_mode="fixture",
        out_dir=str(out), device="cpu", seed=7, model=_model_config(),
    )
    manifest = train(config)
    assert manifest["training_mode"] == "fixture"
    assert manifest["g2_evidence"] is False
    assert manifest["data_selection"]["mode"] == "fixture"
    assert manifest["data_selection"]["g2_evidence"] is False


def test_g2_verified_data_and_manifest_still_blocked_before_training(tmp_path):
    src = tmp_path / "approved.txt"
    src.write_text("approved synthetic training text", encoding="utf-8")
    tok_path = tmp_path / "tokenizer.json"
    tok = Tokenizer.train(["approved synthetic training text"], vocab_size=280)
    tok.save(tok_path)
    tok_sha = hashlib.sha256(tok_path.read_bytes()).hexdigest()
    src_sha = hashlib.sha256(src.read_bytes()).hexdigest()
    data_manifest = {
        "schema": "genesis-training-data-manifest/v1",
        "split_id": "approved-train",
        "split_role": "train",
        "tokenizer_sha256": tok_sha,
        "source_mode": "raw_corpus",
        "sources": [{"path": str(src), "sha256": src_sha, "bytes": src.stat().st_size}],
        "synthetic_components": [],
        "evaluation_hashes": [],
        "excluded_files": [],
    }
    dm_path = tmp_path / "data_manifest.json"
    dm_path.write_text(json.dumps(data_manifest), encoding="utf-8")
    dm_sha = hashlib.sha256(dm_path.read_bytes()).hexdigest()
    out = tmp_path / "g2_blocked"
    eff_cfg = ModelConfig.from_dict({**_model_config().to_dict(), "vocab_size": tok.vocab_size})
    em = synthetic_experiment_manifest()
    em["model_config"] = eff_cfg.to_dict()
    em["tokenizer_sha256"] = tok_sha
    em["corpus_manifest_sha256"] = dm_sha
    em["sft_selection"] = {"mode": "none"}
    em["sft_weight"] = 0.0
    em["splits"]["train"] = "approved-train"
    em["starting_point"] = {"mode": "fresh_baseline", "base_checkpoint": None}
    em["checkpoint_root"] = str(out)
    em["output_root"] = str(tmp_path / "outputs")
    em_path = tmp_path / "experiment.json"
    em_path.write_text(json.dumps(em), encoding="utf-8")
    config = TrainConfig(
        steps=1, batch_size=1, seq_len=8, sft_weight=0.0,
        out_dir=str(out), device="cpu", model=_model_config(),
        training_mode="g2", data_manifest_path=str(dm_path),
        training_split_id="approved-train", tokenizer_path=str(tok_path),
        experiment_manifest_path=str(em_path),
    )
    with pytest.raises(RuntimeError, match="G2 training execution blocked"):
        train(config, corpus_paths=[src])
    assert not out.exists()


def test_g2_manifest_model_config_mismatch_rejected_before_output(tmp_path):
    src = tmp_path / "approved.txt"
    src.write_text("approved synthetic training text", encoding="utf-8")
    tok_path = tmp_path / "tokenizer.json"
    tok = Tokenizer.train(["approved synthetic training text"], vocab_size=280)
    tok.save(tok_path)
    tok_sha = hashlib.sha256(tok_path.read_bytes()).hexdigest()
    dm = {
        "schema": "genesis-training-data-manifest/v1",
        "split_id": "approved-train", "split_role": "train",
        "tokenizer_sha256": tok_sha, "source_mode": "raw_corpus",
        "sources": [{"path": str(src), "sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
                     "bytes": src.stat().st_size}],
        "synthetic_components": [], "evaluation_hashes": [], "excluded_files": [],
    }
    dm_path = tmp_path / "data_manifest.json"
    dm_path.write_text(json.dumps(dm), encoding="utf-8")
    out = tmp_path / "g2_mismatch"
    em = synthetic_experiment_manifest()
    em["model_config"] = ModelConfig.from_dict({**_model_config().to_dict(), "vocab_size": tok.vocab_size}).to_dict()
    em["tokenizer_sha256"] = tok_sha
    em["corpus_manifest_sha256"] = hashlib.sha256(dm_path.read_bytes()).hexdigest()
    em["sft_selection"] = {"mode": "none"}
    em["sft_weight"] = 0.0
    em["splits"]["train"] = "approved-train"
    em["checkpoint_root"] = str(out)
    em_path = tmp_path / "experiment.json"
    em_path.write_text(json.dumps(em), encoding="utf-8")
    config = TrainConfig(
        steps=1, batch_size=1, seq_len=8, sft_weight=0.0,
        out_dir=str(out), device="cpu",
        model=ModelConfig.from_dict({**em["model_config"], "d_model": 64}),
        training_mode="g2", data_manifest_path=str(dm_path),
        training_split_id="approved-train", tokenizer_path=str(tok_path),
        experiment_manifest_path=str(em_path),
    )
    with pytest.raises(ValueError, match="model_config does not match"):
        train(config, corpus_paths=[src])
    assert not out.exists()


def test_explicit_no_sft_mode_records_selection_and_effective_zero(tmp_path):
    out = tmp_path / "no_sft"
    config = TrainConfig(
        steps=1, batch_size=1, seq_len=8, lr=1e-3, warmup_steps=0,
        log_every=1, sft_weight=0.0, vision_weight=0.0, training_mode="fixture",
        out_dir=str(out), device="cpu", seed=7, model=_model_config(),
    )
    manifest = train(config)
    assert manifest["sft_selection"]["mode"] == "none"
    assert manifest["effective_sft_weight"] == 0.0
    assert manifest["training_mode"] == "fixture"
    assert manifest["g2_evidence"] is False
    assert manifest["sft_selection"]["total_records"] == 0
    assert Path(manifest["checkpoint"]).exists()
