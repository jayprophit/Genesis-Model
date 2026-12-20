"""Pure-stdlib held-out contamination and provenance checks for Genesis.

The report deliberately separates four different claims:

1. ``plan_status`` — a syntactically valid ``local_plan.json`` with source
   SHA-256 entries was supplied.
2. ``content_disjoint`` — exact held-out content digests do not appear in that
   plan's sources.
3. ``checkpoint_binding`` — the plan's expected shard digest and the exact plan
   file SHA-256 match the evaluated checkpoint's metadata.
4. ``independent_review`` — a supplied review record's claimed reviewer and
   hashes are consistent with the plan (``REVIEW_RECORD_CONSISTENT``), distinct
   from independently authenticated reviewer identity, independence and
   approval (``INDEPENDENT_REVIEW_VERIFIED``).  No trusted reviewer
   authentication mechanism is currently available, so ``verified`` and
   ``authenticated`` stay false and the release-grade gate remains blocked.

A valid list of hashes by itself is plan-level evidence, not release-grade
provenance.  ``release_grade`` is false until a trusted mechanism establishes
authenticated independent review; no caller-supplied reviewer field can
enable it.  Near-duplicate/template overlap is not inferred from hash-only
plan data.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

_HEX64 = re.compile(r"^[0-9a-fA-F]{64}$")
STATUS_UNVERIFIED = "UNVERIFIED_MISSING_PROVENANCE"
STATUS_PLAN_DISJOINT = "PLAN_CONTENT_DISJOINT"
STATUS_OVERLAP = "OVERLAP_DETECTED"
STATUS_BINDING_MISMATCH = "CHECKPOINT_BINDING_MISMATCH"
STATUS_CHECKPOINT_BOUND = "CHECKPOINT_BOUND_DISJOINT"
STATUS_REVIEW_RECORD_CONSISTENT = "CHECKPOINT_BOUND_DISJOINT_REVIEW_RECORD_CONSISTENT"
REVIEW_RECORD_CONSISTENT = "REVIEW_RECORD_CONSISTENT"
INDEPENDENT_REVIEW_VERIFIED = "INDEPENDENT_REVIEW_VERIFIED"
TRUSTED_REVIEW_AUTHENTICATION_AVAILABLE = False


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _valid_sha(value) -> bool:
    return isinstance(value, str) and bool(_HEX64.match(value))


def load_training_plan(path: Path) -> tuple[dict | None, str | None]:
    """Load and validate a training plan; return ``(plan, error)``.

    This validates syntax/shape only.  It does not establish authenticity or
    checkpoint binding; callers must run ``contamination_report`` with
    checkpoint metadata and review information for those claims.
    """
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, "missing local_plan.json"
    except (OSError, ValueError) as exc:
        return None, f"unreadable/malformed local_plan.json: {type(exc).__name__}"
    if not isinstance(raw, dict):
        return None, "malformed local_plan.json: expected object"
    if "excluded_files" in raw and not (
        isinstance(raw["excluded_files"], list)
        and all(isinstance(item, str) for item in raw["excluded_files"])
    ):
        return None, "malformed local_plan.json: excluded_files must be a string list"
    for key in ("checkpoint_corpus_sha256", "corpus_digest", "tokenizer_sha256",
                "shard_manifest_sha256", "shard_sha256"):
        if key in raw and raw[key] is not None and not _valid_sha(raw[key]):
            return None, f"malformed local_plan.json: invalid {key}"
    if "schema" in raw and not isinstance(raw["schema"], str):
        return None, "malformed local_plan.json: schema must be a string"
    sources = raw.get("sources")
    if not isinstance(sources, list) or not sources:
        return None, "malformed local_plan.json: missing or empty sources list"
    for i, entry in enumerate(sources):
        if not isinstance(entry, dict):
            return None, f"malformed local_plan.json: source {i} is not an object"
        digest = entry.get("sha256")
        if not _valid_sha(digest):
            return None, f"malformed local_plan.json: source {i} missing valid sha256"
        if "path" in entry and not isinstance(entry["path"], str):
            return None, f"malformed local_plan.json: source {i} path must be a string"
    return raw, None


def checkpoint_binding_report(plan: dict | None, plan_sha256: str | None,
                              checkpoint_meta: dict | None) -> dict:
    """Check whether the plan belongs to the evaluated checkpoint.

    Binding requires both (a) the plan's ``checkpoint_corpus_sha256`` matches
    the checkpoint metadata's ``corpus_sha256`` and (b) the exact plan file
    SHA-256 matches ``training_plan_sha256`` in checkpoint metadata.  A hash
    list without those fields is explicitly UNVERIFIED.
    """
    base = {
        "verified": False,
        "status": "UNVERIFIED",
        "plan_sha256": plan_sha256,
        "plan_checkpoint_corpus_sha256": (plan or {}).get("checkpoint_corpus_sha256"),
        "checkpoint_corpus_sha256": None,
        "checkpoint_training_plan_sha256": None,
        "reason": "",
    }
    if plan is None:
        base["reason"] = "training plan missing or malformed"
        return base
    if not isinstance(checkpoint_meta, dict):
        base["status"] = "NOT_PROVIDED"
        base["reason"] = "checkpoint metadata not provided"
        return base
    meta_corpus = checkpoint_meta.get("corpus_sha256")
    meta_plan = checkpoint_meta.get("training_plan_sha256")
    base["checkpoint_corpus_sha256"] = meta_corpus
    base["checkpoint_training_plan_sha256"] = meta_plan
    plan_corpus = plan.get("checkpoint_corpus_sha256")
    if not _valid_sha(meta_corpus) or not _valid_sha(meta_plan):
        base["status"] = "UNVERIFIED"
        base["reason"] = "checkpoint metadata lacks corpus_sha256 or training_plan_sha256"
        return base
    if plan.get("shard_provenance") in ("unverified", "unknown"):
        base["status"] = "UNVERIFIED"
        base["reason"] = "plan marks shard provenance unverified"
        return base
    if not _valid_sha(plan_corpus):
        base["status"] = "UNVERIFIED"
        base["reason"] = "plan lacks checkpoint_corpus_sha256 binding field"
        return base
    if not _valid_sha(plan_sha256):
        base["status"] = "UNVERIFIED"
        base["reason"] = "plan file SHA-256 not provided"
        return base
    if plan_corpus.lower() != meta_corpus.lower():
        base["status"] = "MISMATCH"
        base["reason"] = "plan checkpoint_corpus_sha256 does not match checkpoint corpus_sha256"
        return base
    if plan_sha256.lower() != meta_plan.lower():
        base["status"] = "MISMATCH"
        base["reason"] = "plan file SHA-256 does not match checkpoint training_plan_sha256"
        return base
    base["verified"] = True
    base["status"] = "VERIFIED"
    base["reason"] = "plan file SHA-256 and shard corpus digest match checkpoint metadata"
    return base


def independent_review_report(plan: dict | None, plan_sha256: str | None,
                              review_attestation: dict | None) -> dict:
    """Validate a supplied independent-review record's hash consistency.

    A matching record establishes ``REVIEW_RECORD_CONSISTENT`` only: the
    claimed reviewer name and plan/corpus hashes match.  It does not establish
    reviewer identity, independence or approval.  No trusted authentication
    mechanism is currently implemented, so ``verified`` and ``authenticated``
    are always false and the independent-review release gate stays blocked.
    Fields such as signatures or role claims in caller-supplied JSON are not
    trusted or interpreted as authentication.
    """
    base = {
        "verified": False,
        "record_consistent": False,
        "authenticated": False,
        "record_status": "NOT_PROVIDED",
        "status": "NOT_PROVIDED",
        "authentication": "NO_TRUSTED_REVIEW_AUTHENTICATION_MECHANISM",
        "reviewer_authenticated": False,
        "release_gate": "BLOCKED",
        "reason": "no independent review record supplied",
    }
    if review_attestation is None:
        return base
    if not isinstance(review_attestation, dict):
        base.update({"record_status": "INVALID", "status": "INVALID",
                     "reason": "review record must be an object"})
        return base
    if review_attestation.get("decision") != "APPROVED":
        base.update({"record_status": "REJECTED", "status": "REJECTED",
                     "reason": "review record decision is not APPROVED"})
        return base
    reviewer = review_attestation.get("reviewer")
    if not isinstance(reviewer, str) or not reviewer.strip():
        base.update({"record_status": "INVALID", "status": "INVALID",
                     "reason": "review record lacks claimed reviewer identity"})
        return base
    reviewed_plan = review_attestation.get("reviewed_plan_sha256")
    reviewed_corpus = review_attestation.get("reviewed_corpus_sha256")
    expected_corpus = (plan or {}).get("checkpoint_corpus_sha256")
    if not _valid_sha(reviewed_plan) or not _valid_sha(plan_sha256) or reviewed_plan.lower() != plan_sha256.lower():
        base.update({"record_status": "INVALID", "status": "INVALID",
                     "reason": "review record reviewed_plan_sha256 does not match plan file"})
        return base
    if not _valid_sha(reviewed_corpus) or not _valid_sha(expected_corpus) or reviewed_corpus.lower() != expected_corpus.lower():
        base.update({"record_status": "INVALID", "status": "INVALID",
                     "reason": "review record reviewed_corpus_sha256 does not match plan"})
        return base
    base.update({
        "verified": False,
        "record_consistent": True,
        "authenticated": False,
        "record_status": REVIEW_RECORD_CONSISTENT,
        "status": REVIEW_RECORD_CONSISTENT,
        "authentication": "NO_TRUSTED_REVIEW_AUTHENTICATION_MECHANISM",
        "reviewer_authenticated": False,
        "claimed_reviewer": reviewer,
        "release_gate": "BLOCKED",
        "reason": (
            "review record hashes and claimed reviewer fields match (REVIEW_RECORD_CONSISTENT), "
            "but independent reviewer identity/independence/approval are NOT authenticated; "
            "no trusted review verification mechanism is available"
        ),
    })
    return base


def contamination_report(heldout_hashes: dict[str, str], plan: dict | None,
                         plan_error: str | None = None, *,
                         plan_sha256: str | None = None,
                         checkpoint_meta: dict | None = None,
                         review_attestation: dict | None = None) -> dict:
    """Return a fail-closed provenance/overlap status report."""
    heldout = {}
    for key, value in sorted((heldout_hashes or {}).items()):
        if not isinstance(key, str) or not _valid_sha(value):
            raise ValueError("held-out hashes must map names to 64-hex SHA-256 digests")
        heldout[key] = value.lower()

    plan_status = "VALID" if plan is not None else "MISSING_OR_MALFORMED"
    binding = checkpoint_binding_report(plan, plan_sha256, checkpoint_meta)
    review = independent_review_report(plan, plan_sha256, review_attestation)
    common = {
        "plan_status": plan_status,
        "plan_sha256": plan_sha256,
        "content_disjoint": None,
        "checkpoint_binding": binding,
        "independent_review": review,
        "independent_review_verified": False,
        "release_grade": False,
        "heldout": heldout,
        "method": "exact_content_sha256",
        "near_duplicate_check": "not_available_without_normalized_manifest",
    }
    if plan is None:
        return {
            **common,
            "status": STATUS_UNVERIFIED,
            "checked": False,
            "evaluation_class": "REFUSED_UNVERIFIED",
            "release_grade_blocker": "MISSING_OR_INVALID_PLAN",
            "reason": plan_error or "training plan missing/unvalidated",
            "overlaps": [],
        }

    trained = {entry["sha256"].lower() for entry in plan.get("sources", [])
               if isinstance(entry, dict) and isinstance(entry.get("sha256"), str)}
    overlaps = sorted(name for name, digest in heldout.items() if digest in trained)
    if overlaps:
        return {
            **common,
            "status": STATUS_OVERLAP,
            "checked": True,
            "content_disjoint": False,
            "evaluation_class": "REFUSED_OVERLAP",
            "release_grade_blocker": "OVERLAP_DETECTED",
            "reason": "held-out content digest appears in training plan",
            "overlaps": overlaps,
            "training_files": len(plan.get("sources", [])),
            "excluded_files": plan.get("excluded_files", []),
        }

    common.update({
        "checked": True,
        "content_disjoint": True,
        "training_files": len(plan.get("sources", [])),
        "excluded_files": plan.get("excluded_files", []),
        "overlaps": [],
    })
    binding_status = binding["status"]
    if binding_status == "MISMATCH":
        return {
            **common,
            "status": STATUS_BINDING_MISMATCH,
            "evaluation_class": "REFUSED_CHECKPOINT_BINDING_MISMATCH",
            "release_grade_blocker": "CHECKPOINT_BINDING_MISMATCH",
            "reason": binding["reason"],
        }
    if not binding["verified"]:
        return {
            **common,
            "status": STATUS_PLAN_DISJOINT,
            "evaluation_class": "DIAGNOSTIC_ONLY_PLAN_LEVEL",
            "release_grade_blocker": "CHECKPOINT_BINDING_UNVERIFIED",
            "reason": "plan is syntactically valid and content-disjoint; checkpoint binding is unverified: " + binding["reason"],
        }
    if review["record_consistent"]:
        return {
            **common,
            "status": STATUS_REVIEW_RECORD_CONSISTENT,
            "evaluation_class": "DIAGNOSTIC_ONLY_UNAUTHENTICATED_REVIEW_RECORD",
            "release_grade": False,
            "release_grade_blocker": "TRUSTED_REVIEW_AUTHENTICATION_UNAVAILABLE",
            "reason": (
                "content-disjoint plan is checkpoint-bound and the review record is consistent, "
                "but independent review is unauthenticated and release_grade is blocked: "
                + review["reason"]
            ),
        }
    return {
        **common,
        "status": STATUS_CHECKPOINT_BOUND,
        "evaluation_class": "DIAGNOSTIC_ONLY_UNREVIEWED_PROVENANCE",
        "release_grade": False,
        "release_grade_blocker": "INDEPENDENT_REVIEW_NOT_VERIFIED",
        "reason": "plan-to-checkpoint binding verified; independent dataset review not authenticated: " + review["reason"],
    }
