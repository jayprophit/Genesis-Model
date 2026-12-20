"""Pure-stdlib aggregation helpers for evaluation reports.

Kept free of torch so report arithmetic can be tested without a model runtime.
"""
from __future__ import annotations

import math


def combine_per_file_metrics(per_file: dict) -> dict:
    """Aggregate per-file perplexity rows by scored-token weight.

    This prevents a capped combined pass (``max_blocks``) from reporting only
    the first file's blocks as the combined result. Per-file rows are expected
    to contain ``tokens``, ``blocks``, ``scored_tokens``, ``bytes``, ``loss`` and
    ``bits_per_byte`` where available (None is treated as zero/absent).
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
        loss = row.get("loss")
        nats = float(loss) * scored if loss is not None and scored > 0 else 0.0
        total_tokens += int(row.get("tokens") or 0)
        total_blocks += int(row.get("blocks") or 0)
        total_scored += scored
        total_bytes += int(row.get("bytes") or 0)
        total_nats += nats
    if total_scored <= 0:
        return {
            "tokens": total_tokens,
            "blocks": total_blocks,
            "scored_tokens": 0,
            "bytes": total_bytes,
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
        "loss": round(mean_loss, 6),
        "perplexity": round(math.exp(mean_loss), 4),
        "bits_per_byte": bpb,
    }
