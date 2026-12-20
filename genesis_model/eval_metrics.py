"""Pure-stdlib aggregation helpers for evaluation reports.

Kept free of torch so report arithmetic can be tested without a model runtime.
"""
from __future__ import annotations

import math


def target_byte_count(tokenizer, target_ids) -> int:
    """Exact UTF-8 byte count for scored target token ids.

    The tokenizer's ``byte_length`` expands byte-level BPE/special tokens
    directly; it never counts Python Unicode characters or decode replacement
    characters, and callers pass only scored targets (excluding context tokens).
    """
    return int(tokenizer.byte_length(target_ids))


def combine_per_file_metrics(per_file: dict) -> dict:
    """Aggregate per-file evaluation rows by exact scored quantities.

    Uses raw ``nats_total`` when present (avoids rounding loss from per-file
    ``loss``), otherwise derives nats from ``loss * scored_tokens``. ``bytes``
    is the exact scored-target byte total, not decoded character count. A
    capped combined pass is never used, so every file contributes its own
    scored blocks; missing/empty rows produce None metrics instead of zero
    claims.
    """
    total_tokens = 0
    total_blocks = 0
    total_scored = 0
    total_bytes = 0
    total_nats = 0.0
    for row in (per_file or {}).values():
        if not isinstance(row, dict):
            continue
        scored = int(row.get("scored_tokens") or 0)
        if scored < 0:
            scored = 0
        raw_nats = row.get("nats_total")
        if raw_nats is not None:
            nats = float(raw_nats)
        else:
            loss = row.get("loss")
            nats = float(loss) * scored if loss is not None and scored > 0 else 0.0
        total_tokens += max(0, int(row.get("tokens") or 0))
        total_blocks += max(0, int(row.get("blocks") or 0))
        total_scored += scored
        total_bytes += max(0, int(row.get("bytes") or 0))
        total_nats += nats
    if total_scored <= 0:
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
    mean_loss = total_nats / total_scored
    bpb = None
    if total_bytes > 0:
        bpb = round(total_nats / math.log(2) / total_bytes, 6)
    return {
        "tokens": total_tokens,
        "blocks": total_blocks,
        "scored_tokens": total_scored,
        "bytes": total_bytes,
        "nats_total": total_nats,
        "loss": round(mean_loss, 6),
        "perplexity": round(math.exp(mean_loss), 4),
        "bits_per_byte": bpb,
    }
