"""Pure-stdlib aggregation helpers for evaluation reports.

Kept free of torch so report arithmetic can be tested without a model runtime.
All validation is fail-closed: malformed, negative, non-finite or internally
contradictory measurement rows raise ``ValueError`` rather than being clamped
or silently ignored.
"""
from __future__ import annotations

import math


def target_byte_count(tokenizer, target_ids) -> int:
    """Exact UTF-8 byte count for scored target token ids.

    Callers pass only scored prediction targets (excluding context tokens).
    The tokenizer expands byte-level BPE/special tokens directly; this helper
    never counts Python Unicode characters or decode replacement characters.
    """
    count = int(tokenizer.byte_length(target_ids))
    if count < 0:
        raise ValueError("tokenizer returned a negative byte count")
    return count


def _is_bool(value) -> bool:
    return isinstance(value, bool)


def _require_count(row: dict, key: str, row_name: str) -> int:
    if key not in row or row[key] is None:
        return 0
    value = row[key]
    if _is_bool(value) or not isinstance(value, int):
        raise ValueError(f"{row_name}: {key} must be a non-negative integer")
    if value < 0:
        raise ValueError(f"{row_name}: negative {key} ({value})")
    return value


def _require_finite_nonnegative(value, key: str, row_name: str) -> float:
    if _is_bool(value) or not isinstance(value, (int, float)):
        raise ValueError(f"{row_name}: {key} must be numeric")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{row_name}: {key} must be finite")
    if number < 0.0:
        raise ValueError(f"{row_name}: negative {key} ({number})")
    return number


def _validate_row(row, name: str) -> tuple[int, int, int, int, float]:
    """Validate one per-file row and return normalized additive quantities."""
    if not isinstance(row, dict):
        raise ValueError(f"{name}: metric row must be an object")
    tokens = _require_count(row, "tokens", name)
    blocks = _require_count(row, "blocks", name)
    scored = _require_count(row, "scored_tokens", name)
    nbytes = _require_count(row, "bytes", name)

    raw_nats = row.get("nats_total")
    loss = row.get("loss")
    nats = None if raw_nats is None else _require_finite_nonnegative(raw_nats, "nats_total", name)
    loss_value = None if loss is None else _require_finite_nonnegative(loss, "loss", name)

    if scored == 0:
        if blocks != 0:
            raise ValueError(f"{name}: zero scored_tokens with nonzero blocks ({blocks})")
        if loss_value is not None:
            raise ValueError(f"{name}: zero scored_tokens with non-null loss")
        if nats is not None and nats != 0.0:
            raise ValueError(f"{name}: zero scored_tokens with nonzero nats_total")
        if nbytes != 0:
            raise ValueError(f"{name}: zero scored_tokens with nonzero bytes ({nbytes})")
        if row.get("perplexity") is not None or row.get("bits_per_byte") is not None:
            raise ValueError(f"{name}: zero scored_tokens with non-null derived metrics")
        return tokens, 0, 0, 0, 0.0

    if blocks == 0:
        raise ValueError(f"{name}: scored_tokens > 0 with zero blocks")
    if scored > tokens:
        raise ValueError(f"{name}: scored_tokens ({scored}) exceeds tokens ({tokens})")
    if nbytes == 0:
        raise ValueError(f"{name}: scored_tokens > 0 with zero scored-target bytes")
    if nats is None and loss_value is None:
        raise ValueError(f"{name}: scored_tokens > 0 needs nats_total or loss")
    if nats is None:
        nats = loss_value * scored
    elif loss_value is not None:
        expected_loss = nats / scored
        if not math.isclose(loss_value, expected_loss, rel_tol=1e-5, abs_tol=1e-4):
            raise ValueError(
                f"{name}: contradictory loss ({loss_value}) and nats_total "
                f"({nats}) for scored_tokens {scored}"
            )
    return tokens, blocks, scored, nbytes, nats


def combine_per_file_metrics(per_file: dict) -> dict:
    """Aggregate per-file evaluation rows by exact scored quantities.

    Uses raw ``nats_total`` when present (avoids rounding loss from per-file
    ``loss``), otherwise derives nats from ``loss * scored_tokens``. ``bytes``
    is the exact scored-target UTF-8 byte total. A capped combined pass is
    never used, so every file contributes its own scored blocks; missing/empty
    rows produce None metrics instead of zero claims.

    Raises ``ValueError`` for malformed, negative, non-finite, or internally
    contradictory rows (including a zero-scored row claiming a loss/nats or
    blocks).
    """
    if per_file is None:
        per_file = {}
    if not isinstance(per_file, dict):
        raise ValueError("per_file metrics must be an object keyed by file name")

    total_tokens = 0
    total_blocks = 0
    total_scored = 0
    total_bytes = 0
    total_nats = 0.0
    for name, row in per_file.items():
        tokens, blocks, scored, nbytes, nats = _validate_row(row, str(name))
        total_tokens += tokens
        total_blocks += blocks
        total_scored += scored
        total_bytes += nbytes
        total_nats += nats

    if not math.isfinite(total_nats):
        raise ValueError("aggregate nats_total is not finite")
    if total_scored == 0:
        return {
            "tokens": total_tokens,
            "blocks": total_blocks,
            "scored_tokens": 0,
            "bytes": total_bytes,
            "nats_total": 0.0,
            "loss": None,
            "perplexity": None,
            "bits_per_byte": None,
        }
    if total_bytes == 0:
        raise ValueError("scored_tokens > 0 with zero aggregate bytes")
    mean_loss = total_nats / total_scored
    if not math.isfinite(mean_loss):
        raise ValueError("aggregate mean loss is not finite")
    try:
        perplexity = math.exp(mean_loss)
    except OverflowError as exc:
        raise ValueError("aggregate perplexity overflowed") from exc
    if not math.isfinite(perplexity):
        raise ValueError("aggregate perplexity is not finite")
    bpb = total_nats / math.log(2) / total_bytes
    if not math.isfinite(bpb):
        raise ValueError("aggregate bits-per-byte is not finite")
    return {
        "tokens": total_tokens,
        "blocks": total_blocks,
        "scored_tokens": total_scored,
        "bytes": total_bytes,
        "nats_total": total_nats,
        "loss": round(mean_loss, 6),
        "perplexity": round(perplexity, 4),
        "bits_per_byte": round(bpb, 6),
    }
