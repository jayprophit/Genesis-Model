"""Real held-out evaluation for a Genesis checkpoint.

It loads the checkpoint, checks exact content-digest disjointness against the
training plan, separates plan syntax, content-disjointness, checkpoint binding
and independent-review attestation, and measures bits-per-byte/perplexity on
text the model never saw. Only fully verified provenance is release-grade;
diagnostic mode is explicit and never release-grade.

Usage:
    python scripts/eval_heldout.py --checkpoint runs/local_1m_clean/genesis.pt --device cuda
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from genesis_model.checkpoint import inspect_checkpoint, load_checkpoint  # noqa: E402
from genesis_model.eval import decode_throughput, perplexity  # noqa: E402
from genesis_model.eval_metrics import combine_per_file_metrics  # noqa: E402
from genesis_model.eval_integrity import (  # noqa: E402
    STATUS_BINDING_MISMATCH, STATUS_OVERLAP, contamination_report,
    load_training_plan, sha256_file,
)


def training_plan(checkpoint: Path) -> dict | None:
    """Return a validated local_plan.json beside a checkpoint, or None."""
    plan, _err = load_training_plan(checkpoint.parent / "local_plan.json")
    return plan


def overlap_report(heldout: list[Path], plan: dict | None, plan_error: str | None = None,
                   *, plan_sha256: str | None = None,
                   checkpoint_meta: dict | None = None,
                   review_attestation: dict | None = None) -> dict:
    """Fail-closed overlap plus plan/checkpoint/review provenance report."""
    heldout_hashes = {path.name: sha256_file(path) for path in heldout}
    return contamination_report(
        heldout_hashes, plan, plan_error,
        plan_sha256=plan_sha256,
        checkpoint_meta=checkpoint_meta,
        review_attestation=review_attestation,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--heldout", default=str(ROOT / "data" / "local" / "gutenberg_heldout"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--max-blocks", type=int, default=64,
                        help="how many blocks to score; 0 scores the whole file")
    parser.add_argument("--tool-cases", action="store_true",
                        help="also measure tool-format compliance (slow on a small GPU)")
    parser.add_argument("--allow-unverified-diagnostic", action="store_true",
                        help="explicit diagnostic-only override when plan/checkpoint/review provenance is incomplete; output is UNVERIFIED and never release-grade")
    parser.add_argument("--review-attestation", default=None,
                        help="optional JSON independent-review record matching plan/corpus hashes (local governance evidence, not cryptographically authenticated here)")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)
    heldout_dir = Path(args.heldout)
    if not checkpoint.exists():
        raise SystemExit(f"checkpoint not found: {checkpoint}")
    files = sorted(heldout_dir.glob("*.txt"))
    if not files:
        raise SystemExit(f"no held-out text files in {heldout_dir}")

    plan_path = checkpoint.parent / "local_plan.json"
    plan, plan_error = load_training_plan(plan_path)
    plan_sha256 = sha256_file(plan_path) if plan_path.exists() else None
    checkpoint_meta = inspect_checkpoint(checkpoint).get("meta", {})
    review_attestation = None
    if args.review_attestation:
        try:
            review_attestation = json.loads(Path(args.review_attestation).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise SystemExit(f"unreadable review attestation: {type(exc).__name__}") from exc
    overlap = overlap_report(
        files, plan, plan_error,
        plan_sha256=plan_sha256,
        checkpoint_meta=checkpoint_meta,
        review_attestation=review_attestation,
    )
    if overlap["status"] == STATUS_OVERLAP:
        raise SystemExit(
            "OVERLAP_DETECTED: refusing held-out evaluation; these files are in the training plan: "
            + ", ".join(overlap["overlaps"])
        )
    if overlap["status"] == STATUS_BINDING_MISMATCH:
        raise SystemExit(
            "CHECKPOINT_BINDING_MISMATCH: refusing evaluation; "
            + str(overlap.get("reason", "plan does not belong to checkpoint"))
        )
    # The release-grade gate is closed until a trusted review-authentication
    # mechanism verifies reviewer identity, independence and approval. A
    # caller-supplied JSON record can only establish hash consistency.
    if overlap["release_grade"]:
        raise SystemExit(
            "RELEASE_GRADE_BLOCKED: trusted independent-review authentication is not available; "
            "refusing release-grade output from caller-supplied reviewer fields"
        )
    if not args.allow_unverified_diagnostic:
        raise SystemExit(
            f"{overlap['status']}: refusing release-grade held-out evaluation ("
            + str(overlap.get("reason", "incomplete provenance"))
            + "). Release-grade requires trusted authenticated independent review, which is not "
            "currently available; pass --allow-unverified-diagnostic for a clearly diagnostic run."
        )
    evaluation_status = "UNVERIFIED_DIAGNOSTIC"
    release_grade = False

    model, tokenizer, meta = load_checkpoint(checkpoint, map_location=args.device)
    model.to(args.device)
    max_blocks = args.max_blocks if args.max_blocks > 0 else 10**9

    per_file = {}
    for path in files:
        text = path.read_text(encoding="utf-8", errors="replace")
        per_file[path.name] = {
            "file_bytes": len(path.read_bytes()),
            "chars": len(text),
            **perplexity(
                model,
                tokenizer,
                text,
                block_size=args.block_size,
                max_blocks=max_blocks,
            ),
        }

    # Aggregate the per-file rows by scored-token weight. A second capped
    # combined pass would score only the first file's blocks when --max-blocks
    # is set, mislabelling the combined row as all held-out files.
    combined_metrics = combine_per_file_metrics(per_file)

    report = {
        "checkpoint": str(checkpoint),
        "parameters": model.num_parameters(),
        "vocab_size": tokenizer.vocab_size,
        "device": args.device,
        "training": {
            "steps": meta.steps,
            "tokens_seen": meta.tokens_seen,
            "corpus_sha256": meta.corpus_sha256,
            "training_plan_sha256": meta.training_plan_sha256,
        },
        "evaluation_status": evaluation_status,
        "provenance_status": overlap["status"],
        "release_grade": release_grade,
        "release_grade_blocker": overlap.get("release_grade_blocker", "PROVENANCE_INCOMPLETE"),
        "provenance": overlap,
        "overlap": overlap,
        "heldout_files": [path.name for path in files],
        "per_file": per_file,
        "combined": combined_metrics,
        "throughput": decode_throughput(model, tokenizer),
        "notes": [
            "Perplexity is comparable only on the same tokenizer and the same held-out text.",
            "The overlap check compares content digests, not file names.",
            "Combined metrics weight each file's scored blocks by scored tokens (no capped first-file-only combined pass).",
            "Bits-per-byte counts exact UTF-8 bytes of scored prediction targets (context token excluded); metric_version utf8-target-bytes-v2.",
            "Exact content-digest overlap is checked; near-duplicate/template overlap is not inferred from hash-only plan data.",
            "Release-grade provenance requires a syntactically valid plan, verified content-disjointness, verified plan-to-checkpoint binding, and trusted authenticated independent review. A matching review record establishes REVIEW_RECORD_CONSISTENT only; authentication of reviewer identity/independence/approval is not available, so release_grade remains false and this output is diagnostic.",
            "This is a small local model (see parameters above); the numbers are a baseline, not a product claim.",
        ],
    }

    if args.tool_cases:
        from genesis_model.eval import TOOL_CASES, tool_format_accuracy

        report["tool_format"] = tool_format_accuracy(model, tokenizer, TOOL_CASES)

    text = json.dumps(report, indent=2)
    print(text)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
        print(f"wrote {output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
