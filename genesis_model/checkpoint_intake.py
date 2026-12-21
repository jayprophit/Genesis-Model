"""Pure-stdlib Genesis checkpoint intake validation.

This module never imports torch and never deserializes checkpoint files.
``inventory_checkpoint`` is a hash/size inventory only.  Structural validation
operates on an already-deserialized in-memory payload (supplied by a caller
that used ``torch.load(..., weights_only=True)``).  Passing structural checks
is not proof that an arbitrary untrusted file is safe and does not establish
release-grade provenance or independent review.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

from .config import ModelConfig, VisionConfig
from .tokenizer import BASE_OFFSET, SPECIAL_TOKENS, Tokenizer

FORMAT_VERSION = 1
STATUS_HASH_ONLY = "HASH_ONLY"
STATUS_STRUCTURE_VALIDATED = "STRUCTURE_VALIDATED"
STATUS_PROVENANCE_BOUND = "PROVENANCE_BOUND"
STATUS_NOT_VERIFIED = "NOT_VERIFIED"
ALL_STATES = (
    STATUS_HASH_ONLY,
    STATUS_STRUCTURE_VALIDATED,
    STATUS_PROVENANCE_BOUND,
    STATUS_NOT_VERIFIED,
)

_CONFIG_FIELDS = tuple(ModelConfig.__dataclass_fields__)
_VISION_FIELDS = tuple(VisionConfig.__dataclass_fields__)
_META_REQUIRED = (
    "name", "version", "created_at", "steps", "tokens_seen",
    "corpus_sha256", "training_history", "notes",
)
_META_ALLOWED = _META_REQUIRED + ("training_plan_sha256",)
_PAYLOAD_REQUIRED = ("format_version", "config", "tokenizer", "state_dict", "meta")
_PAYLOAD_ALLOWED = _PAYLOAD_REQUIRED + ("optimizer",)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_hex64(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    return all(c in "0123456789abcdefABCDEF" for c in value)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inventory_checkpoint(path: str | Path) -> dict:
    """Hash and size inventory only. Never imports torch or opens as a pickle."""
    p = Path(path)
    report = {
        "path": str(p),
        "exists": False,
        "is_file": False,
        "size_bytes": None,
        "sha256": None,
        "status": STATUS_NOT_VERIFIED,
        "torch_used": False,
        "deserialized": False,
        "scope": "hash_size_inventory_no_deserialization",
        "errors": [],
    }
    try:
        exists = p.exists()
        is_file = p.is_file()
    except OSError as exc:
        report["errors"].append(f"cannot stat checkpoint: {type(exc).__name__}")
        return report
    if not exists:
        report["errors"].append("checkpoint file does not exist")
        return report
    if not is_file:
        report["errors"].append("checkpoint path is not a regular file")
        return report
    try:
        report["size_bytes"] = p.stat().st_size
        report["sha256"] = sha256_file(p)
    except OSError as exc:
        report["errors"].append(f"cannot read checkpoint bytes: {type(exc).__name__}")
        return report
    report.update({
        "exists": True,
        "is_file": True,
        "status": STATUS_HASH_ONLY,
    })
    return report


def validate_model_config_dict(config: Any) -> tuple[ModelConfig | None, list[str]]:
    """Strictly validate a serialized ModelConfig dictionary."""
    errors: list[str] = []
    if not isinstance(config, dict):
        return None, ["model config must be an object"]
    keys = set(config)
    missing = sorted(set(_CONFIG_FIELDS) - keys)
    unknown = sorted(keys - set(_CONFIG_FIELDS))
    if missing:
        errors.append("model config missing fields: " + ", ".join(missing))
    if unknown:
        errors.append("model config has unknown fields: " + ", ".join(unknown))
    if errors:
        return None, errors

    for key in ("vocab_size", "d_model", "n_layers", "n_heads", "n_kv_heads",
                "d_ff", "max_seq_len"):
        value = config[key]
        if not _is_int(value) or value <= 0:
            errors.append(f"model config {key} must be a positive integer")
    rope = config.get("rope_theta")
    if not _is_finite_number(rope) or float(rope) <= 0:
        errors.append("model config rope_theta must be finite and positive")
    dropout = config.get("dropout")
    if not _is_finite_number(dropout) or not (0.0 <= float(dropout) < 1.0):
        errors.append("model config dropout must be finite in [0, 1)")
    if not isinstance(config.get("tie_embeddings"), bool):
        errors.append("model config tie_embeddings must be boolean")
    eps = config.get("norm_eps")
    if not _is_finite_number(eps) or float(eps) <= 0:
        errors.append("model config norm_eps must be finite and positive")

    vision = config.get("vision")
    if vision is not None:
        if not isinstance(vision, dict):
            errors.append("model config vision must be an object or null")
        else:
            vk = set(vision)
            vmissing = sorted(set(_VISION_FIELDS) - vk)
            vunknown = sorted(vk - set(_VISION_FIELDS))
            if vmissing:
                errors.append("vision config missing fields: " + ", ".join(vmissing))
            if vunknown:
                errors.append("vision config has unknown fields: " + ", ".join(vunknown))
            if not vmissing and not vunknown:
                for key in ("image_size", "patch_size", "width", "layers", "heads"):
                    val = vision[key]
                    if not _is_int(val) or val <= 0:
                        errors.append(f"vision config {key} must be a positive integer")
                vdrop = vision.get("dropout")
                if not _is_finite_number(vdrop) or not (0.0 <= float(vdrop) < 1.0):
                    errors.append("vision config dropout must be finite in [0, 1)")
    if errors:
        return None, errors
    try:
        return ModelConfig.from_dict(config), []
    except (TypeError, ValueError) as exc:
        return None, [f"invalid model config: {exc}"]


def validate_tokenizer_dict(data: Any) -> tuple[Tokenizer | None, list[str]]:
    """Strictly validate a serialized byte-level BPE tokenizer."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return None, ["tokenizer must be an object"]
    required = {"version", "special_tokens", "merges"}
    if set(data) != required:
        missing = sorted(required - set(data))
        unknown = sorted(set(data) - required)
        if missing:
            errors.append("tokenizer missing fields: " + ", ".join(missing))
        if unknown:
            errors.append("tokenizer has unknown fields: " + ", ".join(unknown))
        return None, errors
    if not _is_int(data["version"]) or data["version"] != 1:
        errors.append("unsupported tokenizer version")
    specials = data["special_tokens"]
    if not isinstance(specials, list) or tuple(specials) != SPECIAL_TOKENS:
        errors.append("tokenizer special-token layout does not match runtime")
    merges = data["merges"]
    if not isinstance(merges, list):
        errors.append("tokenizer merges must be a list")
    else:
        parsed: list[tuple[int, int]] = []
        for index, pair in enumerate(merges):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                errors.append(f"tokenizer merge {index} must be a pair")
                break
            left, right = pair
            if not _is_int(left) or not _is_int(right) or left < 0 or right < 0:
                errors.append(f"tokenizer merge {index} must contain non-negative integers")
                break
            limit = BASE_OFFSET + index
            if left >= limit or right >= limit:
                errors.append(f"tokenizer merge {index} references a later token id")
                break
            parsed.append((left, right))
        if not errors:
            try:
                return Tokenizer(merges=parsed, special_tokens=tuple(specials)), []
            except (TypeError, ValueError) as exc:
                errors.append(f"invalid tokenizer: {exc}")
    return None, errors


def validate_checkpoint_meta_dict(meta: Any) -> tuple[dict | None, list[str]]:
    errors: list[str] = []
    if not isinstance(meta, dict):
        return None, ["checkpoint metadata must be an object"]
    keys = set(meta)
    missing = sorted(set(_META_REQUIRED) - keys)
    unknown = sorted(keys - set(_META_ALLOWED))
    if missing:
        errors.append("checkpoint metadata missing fields: " + ", ".join(missing))
    if unknown:
        errors.append("checkpoint metadata has unknown fields: " + ", ".join(unknown))
    if missing or unknown:
        return None, errors
    for key in ("name", "version"):
        if not isinstance(meta[key], str) or not meta[key].strip():
            errors.append(f"checkpoint metadata {key} must be a non-empty string")
    created = meta["created_at"]
    if not _is_finite_number(created) or float(created) < 0:
        errors.append("checkpoint metadata created_at must be finite and non-negative")
    for key in ("steps", "tokens_seen"):
        val = meta[key]
        if not _is_int(val) or val < 0:
            errors.append(f"checkpoint metadata {key} must be a non-negative integer")
    for key in ("corpus_sha256", "training_plan_sha256"):
        if key not in meta:
            if key == "training_plan_sha256":
                continue
            errors.append(f"checkpoint metadata {key} is required")
            continue
        val = meta[key]
        if val != "" and not _is_hex64(val):
            errors.append(f"checkpoint metadata {key} must be empty or 64-hex SHA-256")
    history = meta["training_history"]
    if not isinstance(history, list) or not all(isinstance(item, dict) for item in history):
        errors.append("checkpoint metadata training_history must be a list of objects")
    if not isinstance(meta["notes"], str):
        errors.append("checkpoint metadata notes must be a string")
    if errors:
        return None, errors
    normalized = dict(meta)
    normalized.setdefault("training_plan_sha256", "")
    return normalized, []


def validate_checkpoint_payload(payload: Any) -> dict:
    """Validate an already-deserialized checkpoint payload (no torch import)."""
    errors: list[str] = []
    report: dict[str, Any] = {
        "valid": False,
        "status": STATUS_NOT_VERIFIED,
        "format_version": None,
        "model_vocab_size": None,
        "tokenizer_vocab_size": None,
        "config": None,
        "meta": None,
        "task": "structure_only_not_release_grade",
        "errors": errors,
    }
    if not isinstance(payload, dict):
        errors.append("checkpoint payload must be a mapping")
        return report
    missing = sorted(set(_PAYLOAD_REQUIRED) - set(payload))
    unknown = sorted(set(payload) - set(_PAYLOAD_ALLOWED))
    if missing:
        errors.append("checkpoint payload missing fields: " + ", ".join(missing))
    if unknown:
        errors.append("checkpoint payload has unknown fields: " + ", ".join(unknown))
    if missing:
        return report
    version = payload["format_version"]
    report["format_version"] = version
    if not _is_int(version) or version != FORMAT_VERSION:
        errors.append(f"unsupported checkpoint format_version: {version!r}")
    config, config_errors = validate_model_config_dict(payload["config"])
    errors.extend(config_errors)
    tokenizer, tokenizer_errors = validate_tokenizer_dict(payload["tokenizer"])
    errors.extend(tokenizer_errors)
    meta, meta_errors = validate_checkpoint_meta_dict(payload["meta"])
    errors.extend(meta_errors)
    state = payload["state_dict"]
    if not isinstance(state, dict) or not state:
        errors.append("checkpoint state_dict must be a non-empty object")
    elif not all(isinstance(key, str) and key for key in state):
        errors.append("checkpoint state_dict keys must be non-empty strings")
    if "optimizer" in payload and not isinstance(payload["optimizer"], dict):
        errors.append("checkpoint optimizer must be an object when present")

    if config is not None:
        report["model_vocab_size"] = config.vocab_size
    if tokenizer is not None:
        report["tokenizer_vocab_size"] = tokenizer.vocab_size
    if config is not None and tokenizer is not None:
        if config.vocab_size != tokenizer.vocab_size:
            errors.append(
                "tokenizer vocabulary size "
                f"({tokenizer.vocab_size}) does not match model vocab_size "
                f"({config.vocab_size})"
            )
    if config is not None:
        report["config"] = config.to_dict()
    if meta is not None:
        report["meta"] = meta
    if not errors:
        report["valid"] = True
        report["status"] = STATUS_STRUCTURE_VALIDATED
    return report


def classify_intake(inventory: dict, structure: dict | None = None,
                    provenance: dict | None = None) -> dict:
    """Combine inventory/structure/provenance reports into one intake state.

    PROVENANCE_BOUND means the checkpoint-binding report verified the exact
    plan hash and shard digest.  It never grants release-grade status, which
    additionally requires trusted authenticated independent review.
    """
    inv_status = inventory.get("status") if isinstance(inventory, dict) else None
    report = {
        "status": STATUS_NOT_VERIFIED,
        "torch_used": bool(inventory.get("torch_used", False)) if isinstance(inventory, dict) else False,
        "deserialized": bool(inventory.get("deserialized", False)) if isinstance(inventory, dict) else False,
        "structure_valid": None,
        "checkpoint_binding_verified": False,
        "release_grade": False,
        "release_grade_blocker": "TRUSTED_REVIEW_AUTHENTICATION_UNAVAILABLE",
        "errors": list(inventory.get("errors", [])) if isinstance(inventory, dict) else ["invalid inventory report"],
    }
    if inv_status != STATUS_HASH_ONLY:
        return report
    if structure is None:
        report["status"] = STATUS_HASH_ONLY
        return report
    report["structure_valid"] = bool(structure.get("valid"))
    if not structure.get("valid"):
        report["errors"].extend(structure.get("errors", []))
        return report
    if provenance is None:
        report["status"] = STATUS_STRUCTURE_VALIDATED
        return report
    binding = provenance.get("checkpoint_binding", provenance) if isinstance(provenance, dict) else {}
    if not isinstance(binding, dict):
        report["errors"].append("invalid checkpoint binding report")
        return report
    report["checkpoint_binding_verified"] = bool(binding.get("verified"))
    if binding.get("verified") and binding.get("status") == "VERIFIED":
        report["status"] = STATUS_PROVENANCE_BOUND
    elif binding.get("status") == "MISMATCH":
        report["errors"].append(str(binding.get("reason", "checkpoint binding mismatch")))
    else:
        report["status"] = STATUS_STRUCTURE_VALIDATED
        report["provenance_unverified_reason"] = binding.get("reason", "binding not verified")
    return report
