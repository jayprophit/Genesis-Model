"""Pure-stdlib G2 entrypoint authorization guard and read-only dry-run report.

No trusted training-authorization gate exists. Caller-supplied approval text,
manifest claims and plan hashes are never accepted as authorization. Refusals
happen before output-file creation or data-preparation work.
"""
from __future__ import annotations

AUTHORIZATION_STATUS = "UNAVAILABLE"
EXECUTION_BLOCKER = "TRUSTED_TRAINING_AUTHORIZATION_GATE_UNAVAILABLE"
DRY_RUN_STATUS = "DRY_RUN_VALIDATION_ONLY"


class G2AuthorizationError(RuntimeError):
    """Raised before any G2 output/data-preparation/training side effect."""


def require_g2_training_authorization(
    entrypoint: str,
    *,
    operation: str = "g2_training",
    caller_approval: str | None = None,
) -> None:
    """Always refuse G2 execution while no trusted authorization gate exists."""
    claim_note = ""
    if caller_approval is not None:
        claim_note = "; caller-supplied approval/claim text was ignored"
    raise G2AuthorizationError(
        f"{entrypoint}: {operation} refused before any output-file creation, "
        f"tokenizer training, sharding or optimizer step: {EXECUTION_BLOCKER}"
        f"{claim_note}"
    )


def dry_run_report(
    entrypoint: str,
    *,
    corpus_files: list[str],
    corpus_bytes: int,
    training_split_id: str,
    sft_selection: dict,
    output_path: str,
    experiment_manifest_path: str | None = None,
) -> dict:
    """Deterministic, read-only validation report; never authorizes or writes."""
    return {
        "schema": "genesis-g2-entrypoint-dry-run/v1",
        "status": DRY_RUN_STATUS,
        "entrypoint": entrypoint,
        "corpus_files": list(corpus_files),
        "corpus_file_count": len(corpus_files),
        "corpus_bytes": int(corpus_bytes),
        "training_split_id": training_split_id,
        "sft_selection": sft_selection,
        "output_path": output_path,
        "experiment_manifest_path": experiment_manifest_path,
        "authorization_status": AUTHORIZATION_STATUS,
        "authorization_effective": False,
        "execution_blocker": EXECUTION_BLOCKER,
        "files_written": False,
        "tokenizer_trained": False,
        "shard_created": False,
        "checkpoint_written": False,
        "training_started": False,
        "training_authorized": False,
        "notes": [
            "Read-only validation only; no tokenizer, shard, plan, checkpoint or output directory was created.",
            "No trusted training-authorization gate exists; this report does not authorize data preparation or training.",
        ],
    }
