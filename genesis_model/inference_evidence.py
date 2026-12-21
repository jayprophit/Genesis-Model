"""Pure-stdlib genesis-inference-evidence/v1 validation.

Hash consistency is deliberately separate from authenticated model inference.
This module has no trusted inference-producer verifier, so a structurally valid
and hash-consistent record still reports AUTHENTICATION_UNAVAILABLE,
authenticated=false, independently_verified=false and release_grade=false.
Caller-supplied signatures, roles, checkpoint IDs and output-source strings are
never treated as authentication.
"""
from __future__ import annotations

import hashlib
import math
import re
from typing import Any

SCHEMA = "genesis-inference-evidence/v1"
VALIDATION_SCHEMA = "genesis-inference-evidence-validation/v1"
AUTHENTICATION_STATUS = "AUTHENTICATION_UNAVAILABLE"
_HEX64 = re.compile(r"^[0-9a-fA-F]{64}$")
_DRIVE = re.compile(r"^[A-Za-z]:")
_ALLOWED_KEYS = {
    "schema", "evidence_id", "evidence_version", "checkpoint_sha256",
    "tokenizer_sha256", "evaluation_set_sha256", "case_id", "output_source",
    "output_sha256", "artifact_path", "decoding", "runtime_claim",
}
_REQUIRED_KEYS = _ALLOWED_KEYS - {"artifact_path"}
_OUTPUT_SOURCES = {"model_generated", "recorded_user_supplied", "synthetic_fixture"}


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_nonnegative_int(value: Any) -> bool:
    return _is_int(value) and value >= 0


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_hex64(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEX64.match(value))


def _nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _safe_relative_path(value: Any) -> bool:
    if not _nonempty_str(value) or "\x00" in value:
        return False
    if value.startswith(("/", "\\")) or _DRIVE.match(value):
        return False
    normalized = value.replace("\\", "/")
    parts = normalized.split("/")
    if any(part in ("", ".", "..") for part in parts):
        return False
    return True


def _sha256_text(value: str | bytes) -> str:
    data = value if isinstance(value, bytes) else value.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def validate_inference_evidence(
    record: Any,
    *,
    expected_checkpoint_sha256: str,
    expected_tokenizer_sha256: str,
    expected_evaluation_set_sha256: str,
    expected_case_id: str,
    expected_output_sha256: str | None = None,
    output_text: str | bytes | None = None,
) -> dict:
    """Validate evidence structure/hash consistency; never authenticates inference."""
    structural_errors: list[str] = []
    hash_errors: list[str] = []
    report: dict[str, Any] = {
        "schema": VALIDATION_SCHEMA,
        "evidence_schema": SCHEMA,
        "valid": False,
        "structural_valid": False,
        "hash_consistent": False,
        "authentication_status": AUTHENTICATION_STATUS,
        "authenticated": False,
        "independently_verified": False,
        "release_grade": False,
        "runtime_claims_verified": False,
        "tool_execution_observed": False,
        "output_source_claimed": None,
        "evidence_manifest_id": None,
        "evidence_version": None,
        "errors": structural_errors + hash_errors,
        "trust_boundaries": {
            "hash_consistency": "STRUCTURAL_HASH_MATCH_ONLY",
            "model_inference_authentication": "AUTHENTICATION_UNAVAILABLE",
            "runtime_claims": "CALLER_SUPPLIED_UNVERIFIED",
            "real_tool_execution": "NOT_OBSERVED",
            "independent_verification": "NOT_AVAILABLE",
            "release_grade": False,
        },
        "notes": [
            "Hash consistency does not authenticate model inference.",
            "No trusted producer/verifier mechanism is available in this module.",
            "Caller-supplied signatures, roles, checkpoint IDs and output_source are not trusted.",
        ],
    }
    if not isinstance(record, dict):
        structural_errors.append("evidence record must be an object")
        return report
    keys = set(record)
    missing = sorted(_REQUIRED_KEYS - keys)
    unknown = sorted(keys - _ALLOWED_KEYS)
    if missing:
        structural_errors.append("evidence missing fields: " + ", ".join(missing))
    if unknown:
        structural_errors.append("evidence has unknown/forged fields: " + ", ".join(unknown))
    if missing:
        return report
    if record.get("schema") != SCHEMA:
        structural_errors.append(f"schema must be {SCHEMA}")
    if not _nonempty_str(record.get("evidence_id")):
        structural_errors.append("evidence_id must be a non-empty string")
    if not _is_int(record.get("evidence_version")) or record.get("evidence_version") != 1:
        structural_errors.append("evidence_version must be integer 1")
    for field in ("checkpoint_sha256", "tokenizer_sha256", "evaluation_set_sha256", "output_sha256"):
        if not _is_hex64(record.get(field)):
            structural_errors.append(f"{field} must be 64-hex SHA-256")
    if not _nonempty_str(record.get("case_id")):
        structural_errors.append("case_id must be a non-empty string")
    if record.get("output_source") not in _OUTPUT_SOURCES:
        structural_errors.append("output_source is not an allowed schema value")
    if "artifact_path" in record and not _safe_relative_path(record["artifact_path"]):
        structural_errors.append("artifact_path must be a safe relative path without traversal")

    decoding = record.get("decoding")
    if not isinstance(decoding, dict) or set(decoding) != {
        "temperature", "top_k", "top_p", "max_new_tokens", "seed"
    }:
        structural_errors.append("decoding needs temperature, top_k, top_p, max_new_tokens, seed")
    else:
        temp = decoding["temperature"]
        if not _is_finite_number(temp) or float(temp) < 0:
            structural_errors.append("decoding.temperature must be finite and non-negative")
        top_k = decoding["top_k"]
        if top_k is not None and (not _is_int(top_k) or top_k <= 0):
            structural_errors.append("decoding.top_k must be null or positive integer")
        top_p = decoding["top_p"]
        if top_p is not None and (not _is_finite_number(top_p) or not (0 < float(top_p) <= 1)):
            structural_errors.append("decoding.top_p must be null or finite in (0, 1]")
        if not _is_nonnegative_int(decoding["max_new_tokens"]):
            structural_errors.append("decoding.max_new_tokens must be a non-negative integer")
        seed = decoding["seed"]
        if seed is not None and not _is_nonnegative_int(seed):
            structural_errors.append("decoding.seed must be null or non-negative integer")

    runtime = record.get("runtime_claim")
    if not isinstance(runtime, dict) or set(runtime) != {
        "device", "steps_executed", "started_at", "completed_at",
        "timed_out", "duration_seconds"
    }:
        structural_errors.append(
            "runtime_claim needs device, steps_executed, started_at, completed_at, "
            "timed_out, duration_seconds"
        )
    else:
        if not _nonempty_str(runtime["device"]):
            structural_errors.append("runtime_claim.device must be non-empty")
        if not _is_nonnegative_int(runtime["steps_executed"]):
            structural_errors.append("runtime_claim.steps_executed must be non-negative integer")
        for field in ("started_at", "completed_at"):
            if runtime[field] is not None and not _nonempty_str(runtime[field]):
                structural_errors.append(f"runtime_claim.{field} must be null or non-empty string")
        if not isinstance(runtime["timed_out"], bool):
            structural_errors.append("runtime_claim.timed_out must be boolean")
        duration = runtime["duration_seconds"]
        if duration is not None and (not _is_finite_number(duration) or float(duration) < 0):
            structural_errors.append("runtime_claim.duration_seconds must be null or non-negative finite")

    # Expected bindings are mandatory for consistency assertions.
    for name, value, pattern in (
        ("expected_checkpoint_sha256", expected_checkpoint_sha256, True),
        ("expected_tokenizer_sha256", expected_tokenizer_sha256, True),
        ("expected_evaluation_set_sha256", expected_evaluation_set_sha256, True),
    ):
        if pattern and not _is_hex64(value):
            hash_errors.append(f"{name} must be 64-hex SHA-256")
    if not _nonempty_str(expected_case_id):
        hash_errors.append("expected_case_id must be non-empty")
    if expected_output_sha256 is not None and not _is_hex64(expected_output_sha256):
        hash_errors.append("expected_output_sha256 must be 64-hex SHA-256")

    if not structural_errors:
        if isinstance(record["checkpoint_sha256"], str) and record["checkpoint_sha256"].lower() != str(expected_checkpoint_sha256).lower():
            hash_errors.append("checkpoint_sha256 mismatch")
        if isinstance(record["tokenizer_sha256"], str) and record["tokenizer_sha256"].lower() != str(expected_tokenizer_sha256).lower():
            hash_errors.append("tokenizer_sha256 mismatch")
        if isinstance(record["evaluation_set_sha256"], str) and record["evaluation_set_sha256"].lower() != str(expected_evaluation_set_sha256).lower():
            hash_errors.append("evaluation_set_sha256 mismatch")
        if isinstance(record["case_id"], str) and record["case_id"] != expected_case_id:
            hash_errors.append("case_id mismatch")
        checks: list[tuple[str, str]] = []
        if expected_output_sha256 is not None:
            checks.append(("expected_output_sha256", expected_output_sha256.lower()))
        if output_text is not None:
            checks.append(("output_text", _sha256_text(output_text)))
        if not checks:
            hash_errors.append("output identity not supplied for hash comparison")
        else:
            for label, digest in checks:
                if record["output_sha256"].lower() != digest:
                    hash_errors.append(f"output_sha256 mismatch against {label}")
            if len({d for _, d in checks}) > 1:
                hash_errors.append("expected output hash and supplied output_text disagree")
        report.update({
            "output_source_claimed": record["output_source"],
            "evidence_manifest_id": record["evidence_id"],
            "evidence_version": record["evidence_version"],
            "output_sha256_checked": record["output_sha256"].lower(),
        })

    report["structural_valid"] = not structural_errors
    report["hash_consistent"] = (not structural_errors) and (not hash_errors)
    report["valid"] = report["structural_valid"] and report["hash_consistent"]
    report["errors"] = structural_errors + hash_errors
    return report
