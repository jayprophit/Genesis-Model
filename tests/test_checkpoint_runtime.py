"""CPU PyTorch tests for strict checkpoint save/load/inspect validation."""
from pathlib import Path

import pytest

from genesis_model.checkpoint import (
    CheckpointMeta, inspect_checkpoint, load_checkpoint, save_checkpoint,
)
from genesis_model.config import ModelConfig
from genesis_model.model import GenesisModel
from genesis_model.tokenizer import Tokenizer


def _tiny(tmp_path: Path):
    tok = Tokenizer.train(["abc abc abc abc", "hello world"], vocab_size=280)
    cfg = ModelConfig(
        vocab_size=tok.vocab_size, d_model=32, n_layers=1, n_heads=2,
        n_kv_heads=1, d_ff=64, max_seq_len=16, vision=None,
    )
    return GenesisModel(cfg), tok


def test_save_inspect_load_synthetic_checkpoint(tmp_path):
    model, tok = _tiny(tmp_path)
    path = tmp_path / "synthetic.pt"
    meta = CheckpointMeta(steps=3, tokens_seen=48, corpus_sha256="", notes="synthetic")
    save_checkpoint(path, model, tok, meta)
    inspected = inspect_checkpoint(path)
    assert inspected["format_version"] == 1
    assert inspected["structure_status"] == "STRUCTURE_VALIDATED"
    assert inspected["model_vocab_size"] == inspected["tokenizer_vocab_size"] == tok.vocab_size
    assert inspected["meta"]["steps"] == 3
    assert "weights_only=True" in inspected["load_mode"]
    assert inspected["risk_note"]
    loaded_model, loaded_tok, loaded_meta = load_checkpoint(path, map_location="cpu")
    assert loaded_meta.steps == 3
    assert loaded_tok.vocab_size == loaded_model.config.vocab_size
    assert loaded_model.num_parameters() == model.num_parameters()


def test_save_rejects_tokenizer_vocab_mismatch(tmp_path):
    _model, tok = _tiny(tmp_path)
    bad_cfg = ModelConfig(
        vocab_size=tok.vocab_size + 1, d_model=32, n_layers=1, n_heads=2,
        n_kv_heads=1, d_ff=64, max_seq_len=16, vision=None,
    )
    with pytest.raises(ValueError, match="vocabulary size"):
        save_checkpoint(tmp_path / "bad.pt", GenesisModel(bad_cfg), tok, CheckpointMeta())
