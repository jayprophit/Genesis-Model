"""CPU PyTorch checks for exact target-byte and block-boundary accounting."""
import math

import torch

from genesis_model.config import ModelConfig
from genesis_model.eval import perplexity
from genesis_model.model import GenesisModel
from genesis_model.tokenizer import Tokenizer


def _tiny_model():
    torch.manual_seed(0)
    config = ModelConfig(
        vocab_size=300, d_model=32, n_layers=1, n_heads=2, n_kv_heads=1,
        d_ff=64, max_seq_len=256,
    )
    model = GenesisModel(config)
    model.eval()
    return model


def test_perplexity_excludes_context_tokens_and_accounts_exact_blocks_and_bytes():
    tok = Tokenizer.train(
        ["alpha beta gamma delta epsilon zeta eta theta " * 8,
         "café 你好 🧬 rocket 世界 " * 8],
        vocab_size=300,
    )
    text = "alpha beta café 你好 🧬 rocket delta epsilon zeta eta theta " * 4
    ids = tok.encode(text)
    assert len(ids) > 25
    model = _tiny_model()
    full = perplexity(model, tok, text, block_size=8, max_blocks=1000)
    assert full["tokens"] == len(ids)
    assert full["scored_tokens"] == len(ids) - 1
    assert full["bytes"] == tok.byte_length(ids[1:])
    expected_blocks = math.ceil((len(ids) - 1) / 8)
    assert full["blocks"] == expected_blocks
    assert math.isfinite(full["loss"]) and full["loss"] > 0
    assert math.isfinite(full["bits_per_byte"])
    assert full["metric_version"] == "utf8-target-bytes-v2"
    # Capping blocks scores exactly the first max_blocks*block_size targets.
    capped = perplexity(model, tok, text, block_size=8, max_blocks=2)
    assert capped["blocks"] == 2
    assert capped["scored_tokens"] == 16
    assert capped["bytes"] == tok.byte_length(ids[1:17])
    one = perplexity(model, tok, text, block_size=8, max_blocks=1)
    assert one["blocks"] == 1
    assert one["scored_tokens"] == 8
    assert one["bytes"] == tok.byte_length(ids[1:9])


def test_short_text_has_no_fabricated_metrics():
    tok = Tokenizer.train(["abc abc abc"], vocab_size=280)
    model = _tiny_model()
    out = perplexity(model, tok, "a", block_size=8, max_blocks=4)
    assert out["scored_tokens"] == 0
    assert out["bytes"] == 0
    assert out["loss"] is None and out["perplexity"] is None and out["bits_per_byte"] is None
