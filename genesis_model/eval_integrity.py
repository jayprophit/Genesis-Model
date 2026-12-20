"""Pure-stdlib held-out contamination/provenance checks for Genesis evaluation.

Statuses:
  * VERIFIED_DISJOINT — a valid training plan with source hashes was checked
    and no held-out content digest overlaps;
  * OVERLAP_DETECTED — held-out digest appears in the valid training plan;
  * UNVERIFIED_MISSING_PROVENANCE — plan missing/malformed or lacks hashes;
    not a contamination-free evaluation and never release-grade.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

_HEX64 = re.compile(r"^[0-9a-fA-F]{64}$")
STATUS_VERIFIED = "VERIFIED_DISJOINT"
STATUS_OVERLAP = "OVERLAP_DETECTED"
STATUS_UNVERIFIED = "UNVERIFIED_MISSING_PROVENANCE"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_training_plan(path: Path) -> tuple[dict | None, str | None]:
    """Load and validate local_plan.json; return (plan, error)."""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, "missing local_plan.json"
    except (OSError, ValueError) as exc:
        return None, f"unreadable/malformed local_plan.json: {type(exc).__name__}"
    if not isinstance(raw, dict):
        return None, "malformed local_plan.json: expected object"
    sources = raw.get("sources")
    if not isinstance(sources, list) or not sources:
        return None, "malformed local_plan.json: missing or empty sources list"
    for i, entry in enumerate(sources):
        if not isinstance(entry, dict):
            return None, f"malformed local_plan.json: source {i} is not an object"
        digest = entry.get("sha256")
        if not isinstance(digest, str) or not _HEX64.match(digest):
            return None, f"malformed local_plan.json: source {i} missing valid sha256"
    return raw, None


def contamination_report(heldout_hashes: dict[str, str], plan: dict | None, plan_error: str | None = None) -> dict:
    """Return a fail-closed provenance/overlap status report.

    Exact content digests are compared. Near-duplicate/template overlap is not
    inferred from this hash-only check because the training plan does not carry
    normalized text fingerprints; callers must use split-level prompt/hash
    audits for template-generated evaluation data.
    """
    heldout = {str(k): str(v) for k, v in sorted((heldout_hashes or {}).items())}
    if plan is None:
        return {
            "status": STATUS_UNVERIFIED,
            "checked": False,
            "release_grade": False,
            "reason": plan_error or "training plan missing/unvalidated",
            "overlaps": [],
            "heldout": heldout,
            "method": "exact_content_sha256",
            "near_duplicate_check": "not_available_without_normalized_manifest",
        }
    trained = {entry["sha256"].lower() for entry in plan.get("sources", []) if isinstance(entry, dict) and isinstance(entry.get("sha256"), str)}
    overlaps = sorted(name for name, digest in heldout.items() if digest.lower() in trained)
    status = STATUS_OVERLAP if overlaps else STATUS_VERIFIED
    return {
        "status": status,
        "checked": True,
        "release_grade": status == STATUS_VERIFIED,
        "reason": "held-out content digest appears in training plan" if overlaps else "valid plan; no content-digest overlap",
        "overlaps": overlaps,
        "training_files": len(plan.get("sources", [])),
        "excluded_files": plan.get("excluded_files", []),
        "heldout": heldout,
        "method": "exact_content_sha256",
        "near_duplicate_check": "not_available_without_normalized_manifest",
    }
