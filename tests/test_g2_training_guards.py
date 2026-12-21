"""CPU PyTorch tests for explicit/no-SFT training guards (no real training run)."""
from pathlib import Path

import pytest

from genesis_model.config import ModelConfig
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


def test_explicit_no_sft_mode_records_selection_and_effective_zero(tmp_path):
    out = tmp_path / "no_sft"
    config = TrainConfig(
        steps=1, batch_size=1, seq_len=8, lr=1e-3, warmup_steps=0,
        log_every=1, sft_weight=0.0, vision_weight=0.0,
        out_dir=str(out), device="cpu", seed=7, model=_model_config(),
    )
    manifest = train(config)
    assert manifest["sft_selection"]["mode"] == "none"
    assert manifest["effective_sft_weight"] == 0.0
    assert manifest["sft_selection"]["total_records"] == 0
    assert Path(manifest["checkpoint"]).exists()
