"""Pure-stdlib genesis-experiment-manifest/v1 validation and dry-run report.

The manifest records immutable experiment configuration only.  Runtime
observations, timestamps and actual results belong in separate run records.
A valid manifest is a planning/validation artifact; it never authorizes or
starts training.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any

from .checkpoint_intake import validate_model_config_dict

SCHEMA = "genesis-experiment-manifest/v1"
METRIC_VERSION = "utf8-target-bytes-v2"
_HEX64 = re.compile(r"^[0-9a-fA-F]{64}$")
_HEX40 = re.compile(r"^[0-9a-fA-F]{40}$")
_EXPERIMENT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{2,127}$")
_ALLOWED_KEYS = {
    "schema", "experiment_id", "source_commit", "source_tree",
    "starting_point", "model_preset", "model_config", "tokenizer_sha256",
    "corpus_manifest_sha256", "sft_selection", "sft_weight", "splits", "random_seed",
    "device", "runtime_config", "budget", "checkpoint_root", "output_root",
    "stop_conditions", "rollback_reference", "evaluation_protocol",
    "authorization",
}
_REQUIRED_KEYS = _ALLOWED_KEYS - {"source_tree"}


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_positive_int(value: Any) -> bool:
    return _is_int(value) and value > 0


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


def _is_json_safe(value: Any) -> bool:
    try:
        json.dumps(value, allow_nan=False, sort_keys=True)
    except (TypeError, ValueError):
        return False
    return True


def _validate_sft_selection(selection: Any, errors: list[str]) -> None:
    if not isinstance(selection, dict):
        errors.append("sft_selection must be an object")
        return
    mode = selection.get("mode")
    if mode == "none":
        if set(selection) != {"mode"}:
            errors.append("sft_selection mode=none must contain only mode")
        return
    if mode != "explicit":
        errors.append("sft_selection mode must be none or explicit")
        return
    required = {"mode", "paths", "manifest_sha256", "total_records"}
    keys = set(selection)
    if keys != required:
        missing = sorted(required - keys)
        unknown = sorted(keys - required)
        if missing:
            errors.append("sft_selection missing fields: " + ", ".join(missing))
        if unknown:
            errors.append("sft_selection has unknown fields: " + ", ".join(unknown))
        return
    if not _is_hex64(selection["manifest_sha256"]):
        errors.append("sft_selection.manifest_sha256 must be 64-hex SHA-256")
    paths = selection["paths"]
    if not isinstance(paths, list) or not paths:
        errors.append("sft_selection.paths must be a non-empty list")
        paths = []
    total = 0
    for i, entry in enumerate(paths):
        if not isinstance(entry, dict) or set(entry) != {"path", "sha256", "records"}:
            errors.append(f"sft_selection.paths[{i}] needs path, sha256 and records")
            continue
        path = entry["path"]
        if not _nonempty_str(path):
            errors.append(f"sft_selection.paths[{i}].path must be non-empty")
        else:
            norm = path.replace("\\", "/").lower()
            if "/data/eval/" in f"/{norm.lstrip('/')}" or norm.startswith("data/eval/"):
                errors.append(f"sft_selection.paths[{i}] must not reference data/eval")
            if any(part in ("dev", "test", "eval", "evaluation", "validation")
                   for part in re.split(r"[^a-z0-9]+", norm.rsplit("/", 1)[-1])):
                errors.append(f"sft_selection.paths[{i}] must not reference an eval/dev/test split")
        if not _is_hex64(entry["sha256"]):
            errors.append(f"sft_selection.paths[{i}].sha256 must be 64-hex SHA-256")
        if not _is_positive_int(entry["records"]):
            errors.append(f"sft_selection.paths[{i}].records must be a positive integer")
        elif _is_int(entry["records"]):
            total += entry["records"]
    if not _is_positive_int(selection["total_records"]):
        errors.append("sft_selection.total_records must be a positive integer")
    elif paths and _is_int(selection["total_records"]) and selection["total_records"] != total:
        errors.append("sft_selection.total_records must equal sum of path records")


def validate_experiment_manifest(manifest: Any) -> dict:
    """Strictly validate immutable experiment configuration; never authorizes."""
    errors: list[str] = []
    report = {
        "schema": SCHEMA,
        "valid": False,
        "errors": errors,
        "training_authorized": False,
        "training_started": False,
        "runtime_observations": None,
        "manifest_sha256": None,
        "notes": [
            "Manifest validation is configuration checking only.",
            "A valid manifest never authorizes or initiates training.",
        ],
    }
    if not isinstance(manifest, dict):
        errors.append("manifest must be an object")
        return report
    keys = set(manifest)
    missing = sorted(_REQUIRED_KEYS - keys)
    unknown = sorted(keys - _ALLOWED_KEYS)
    if missing:
        errors.append("manifest missing fields: " + ", ".join(missing))
    if unknown:
        errors.append("manifest has unknown fields: " + ", ".join(unknown))
    if errors:
        return report
    if manifest.get("schema") != SCHEMA:
        errors.append(f"schema must be {SCHEMA}")
    if not isinstance(manifest.get("experiment_id"), str) or not _EXPERIMENT_ID.match(manifest["experiment_id"]):
        errors.append("experiment_id must match [A-Za-z0-9][A-Za-z0-9._-]{2,127}")
    if not isinstance(manifest.get("source_commit"), str) or not _HEX40.match(manifest["source_commit"]):
        errors.append("source_commit must be a 40-hex Git commit")
    if "source_tree" in manifest:
        if not isinstance(manifest["source_tree"], str) or not _HEX40.match(manifest["source_tree"]):
            errors.append("source_tree must be a 40-hex Git tree when present")
    if not _is_json_safe(manifest):
        errors.append("manifest must be JSON-safe with finite numbers")

    starting = manifest.get("starting_point")
    if not isinstance(starting, dict):
        errors.append("starting_point must be an object")
    else:
        if set(starting) != {"mode", "base_checkpoint"}:
            errors.append("starting_point needs exactly mode and base_checkpoint")
        else:
            mode = starting["mode"]
            base = starting["base_checkpoint"]
            if mode == "fresh_baseline":
                if base is not None:
                    errors.append("fresh_baseline requires base_checkpoint=null")
            elif mode == "historical_resume":
                if not isinstance(base, dict) or set(base) != {"sha256", "path"}:
                    errors.append("historical_resume requires base_checkpoint with sha256 and path")
                else:
                    if not _is_hex64(base["sha256"]):
                        errors.append("base_checkpoint.sha256 must be 64-hex SHA-256")
                    if not _nonempty_str(base["path"]):
                        errors.append("base_checkpoint.path must be non-empty")
            else:
                errors.append("starting_point.mode must be historical_resume or fresh_baseline")

    preset = manifest.get("model_preset")
    if not _nonempty_str(preset):
        errors.append("model_preset must be a non-empty string")
    if "model_config" not in manifest:
        errors.append("model_config missing")
    else:
        _cfg, cfg_errors = validate_model_config_dict(manifest["model_config"])
        errors.extend("model_config: " + err for err in cfg_errors)
    if not _is_hex64(manifest.get("tokenizer_sha256")):
        errors.append("tokenizer_sha256 must be 64-hex SHA-256")
    if not _is_hex64(manifest.get("corpus_manifest_sha256")):
        errors.append("corpus_manifest_sha256 must be 64-hex SHA-256")
    _validate_sft_selection(manifest.get("sft_selection"), errors)
    sft_weight = manifest.get("sft_weight")
    if not _is_finite_number(sft_weight) or float(sft_weight) < 0:
        errors.append("sft_weight must be a finite non-negative number")
    elif isinstance(manifest.get("sft_selection"), dict):
        if manifest["sft_selection"].get("mode") == "none" and float(sft_weight) != 0.0:
            errors.append("sft_weight must be 0 when sft_selection.mode is none")
        if manifest["sft_selection"].get("mode") == "explicit" and float(sft_weight) <= 0.0:
            errors.append("sft_weight must be positive when sft_selection.mode is explicit")

    splits = manifest.get("splits")
    if not isinstance(splits, dict) or set(splits) != {"train", "dev", "evaluation"}:
        errors.append("splits must contain exactly train, dev and evaluation")
    else:
        for key in ("train", "dev", "evaluation"):
            if not _nonempty_str(splits[key]):
                errors.append(f"splits.{key} must be a non-empty string")
        values = [splits[k] for k in ("train", "dev", "evaluation") if isinstance(splits[k], str)]
        if len(set(values)) != len(values):
            errors.append("splits train/dev/evaluation identifiers must be distinct")
    if not _is_int(manifest.get("random_seed")) or manifest["random_seed"] < 0:
        errors.append("random_seed must be a non-negative integer")
    if not _nonempty_str(manifest.get("device")):
        errors.append("device must be a non-empty string")
    if not isinstance(manifest.get("runtime_config"), dict) or not _is_json_safe(manifest["runtime_config"]):
        errors.append("runtime_config must be a JSON-safe object")

    budget = manifest.get("budget")
    if not isinstance(budget, dict) or set(budget) != {
        "max_steps", "max_tokens", "max_wall_clock_seconds"
    }:
        errors.append("budget needs exactly max_steps, max_tokens, max_wall_clock_seconds")
    else:
        if not _is_positive_int(budget["max_steps"]):
            errors.append("budget.max_steps must be a positive integer")
        if not _is_positive_int(budget["max_tokens"]):
            errors.append("budget.max_tokens must be a positive integer")
        wall = budget["max_wall_clock_seconds"]
        if not _is_finite_number(wall) or float(wall) <= 0:
            errors.append("budget.max_wall_clock_seconds must be finite and positive")
    for field in ("checkpoint_root", "output_root", "rollback_reference"):
        if not _nonempty_str(manifest.get(field)):
            errors.append(f"{field} must be a non-empty string")

    stops = manifest.get("stop_conditions")
    if not isinstance(stops, list) or not stops or not all(_nonempty_str(x) for x in stops):
        errors.append("stop_conditions must be a non-empty list of strings")

    protocol = manifest.get("evaluation_protocol")
    if not isinstance(protocol, dict):
        errors.append("evaluation_protocol must be an object")
    else:
        allowed_protocol = {"id", "metric_version", "sealed_set_sha256"}
        if not {"id", "metric_version"}.issubset(protocol) or set(protocol) - allowed_protocol:
            errors.append("evaluation_protocol needs id, metric_version and optional sealed_set_sha256")
        else:
            if not _nonempty_str(protocol["id"]):
                errors.append("evaluation_protocol.id must be non-empty")
            if protocol["metric_version"] != METRIC_VERSION:
                errors.append(f"evaluation_protocol.metric_version must be {METRIC_VERSION}")
            if "sealed_set_sha256" in protocol:
                val = protocol["sealed_set_sha256"]
                if val is not None and not _is_hex64(val):
                    errors.append("evaluation_protocol.sealed_set_sha256 must be null or 64-hex")

    auth = manifest.get("authorization")
    if not isinstance(auth, dict) or set(auth) != {"owner_reference", "status"}:
        errors.append("authorization needs exactly owner_reference and status")
    else:
        if not _nonempty_str(auth["owner_reference"]):
            errors.append("authorization.owner_reference must be non-empty")
        if auth["status"] not in ("NOT_AUTHORIZED", "PENDING", "APPROVED", "REVOKED"):
            errors.append("authorization.status has unsupported value")

    if not errors:
        canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        report["valid"] = True
        report["manifest_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        report["experiment_id"] = manifest["experiment_id"]
        report["source_commit"] = manifest["source_commit"]
        report["starting_point"] = manifest["starting_point"]
        report["model_preset"] = manifest["model_preset"]
        report["tokenizer_sha256"] = manifest["tokenizer_sha256"]
        report["corpus_manifest_sha256"] = manifest["corpus_manifest_sha256"]
        report["sft_selection"] = manifest["sft_selection"]
        report["sft_weight"] = manifest["sft_weight"]
        report["splits"] = manifest["splits"]
        report["budget"] = manifest["budget"]
        report["evaluation_protocol"] = manifest["evaluation_protocol"]
        report["authorization_claim_status"] = manifest["authorization"]["status"]
    return report


def deterministic_dry_run(manifest: Any) -> dict:
    """Return a deterministic validation/dry-run report with no timestamps."""
    validation = validate_experiment_manifest(manifest)
    return {
        "schema": "genesis-experiment-dry-run/v1",
        "dry_run": True,
        "valid": validation["valid"],
        "errors": validation["errors"],
        "manifest_sha256": validation.get("manifest_sha256"),
        "experiment_id": validation.get("experiment_id"),
        "source_commit": validation.get("source_commit"),
        "starting_point": validation.get("starting_point"),
        "model_preset": validation.get("model_preset"),
        "tokenizer_sha256": validation.get("tokenizer_sha256"),
        "corpus_manifest_sha256": validation.get("corpus_manifest_sha256"),
        "sft_selection": validation.get("sft_selection"),
        "sft_weight": validation.get("sft_weight"),
        "splits": validation.get("splits"),
        "budget": validation.get("budget"),
        "evaluation_protocol": validation.get("evaluation_protocol"),
        "authorization_claim_status": validation.get("authorization_claim_status"),
        "authorization_effective": False,
        "training_authorized": False,
        "training_started": False,
        "runtime_observations": None,
        "notes": [
            "Deterministic dry-run report only; no clock, randomness or runtime observations.",
            "A valid manifest cannot authorize or start training.",
        ],
    }


def validate_training_request_against_manifest(manifest: dict, request: dict) -> dict:
    """Compare a training request with the immutable manifest; never authorizes.

    No trusted training-authorization gate exists, so even a fully consistent
    request reports execution_blocked=true and training_authorized=false.
    """
    validation = validate_experiment_manifest(manifest)
    errors: list[str] = []
    report = {
        "schema": "genesis-training-consistency/v1",
        "valid_manifest": validation["valid"],
        "consistent": False,
        "errors": errors,
        "manifest_sha256": validation.get("manifest_sha256"),
        "authorization_claim_status": validation.get("authorization_claim_status"),
        "authorization_effective": False,
        "trusted_training_authorization_gate": "UNAVAILABLE",
        "execution_blocked": True,
        "execution_blocker": "TRUSTED_TRAINING_AUTHORIZATION_GATE_UNAVAILABLE",
        "training_authorized": False,
        "training_started": False,
    }
    if not validation["valid"]:
        errors.append("experiment manifest is invalid")
        return report
    if not isinstance(request, dict):
        errors.append("training request must be an object")
        return report
    required_request = {
        "source_commit", "model_preset", "model_config", "tokenizer_sha256",
        "corpus_manifest_sha256", "starting_point", "training_split_id",
        "sft_selection", "sft_weight", "checkpoint_root", "output_root",
        "max_steps", "max_tokens", "max_wall_clock_seconds",
    }
    missing = sorted(required_request - set(request))
    unknown = sorted(set(request) - required_request)
    if missing:
        errors.append("training request missing fields: " + ", ".join(missing))
    if unknown:
        errors.append("training request has unknown fields: " + ", ".join(unknown))
    if missing:
        return report
    for field in ("source_commit", "model_preset", "tokenizer_sha256",
                  "corpus_manifest_sha256", "checkpoint_root", "output_root"):
        if request[field] != manifest[field]:
            errors.append(f"{field} does not match experiment manifest")
    if request["model_config"] != manifest["model_config"]:
        errors.append("model_config does not match experiment manifest")
    if request["starting_point"] != manifest["starting_point"]:
        errors.append("starting_point/base checkpoint does not match experiment manifest")
    if request["training_split_id"] != manifest["splits"]["train"]:
        errors.append("training_split_id does not match manifest splits.train")
    if not _is_finite_number(request["sft_weight"]) or float(request["sft_weight"]) < 0:
        errors.append("request sft_weight must be finite and non-negative")
    elif not math.isclose(float(request["sft_weight"]), float(manifest["sft_weight"]), rel_tol=0, abs_tol=1e-12):
        errors.append("request sft_weight does not match manifest sft_weight")
    req_sft = request["sft_selection"]
    man_sft = manifest["sft_selection"]
    if not isinstance(req_sft, dict):
        errors.append("request sft_selection must be an object")
    elif req_sft.get("mode") != man_sft.get("mode"):
        errors.append("request sft_selection mode does not match manifest")
    elif man_sft["mode"] == "explicit":
        for field in ("manifest_sha256", "total_records"):
            if req_sft.get(field) != man_sft.get(field):
                errors.append(f"request sft_selection {field} does not match manifest")
        req_paths = req_sft.get("paths")
        if not isinstance(req_paths, list):
            errors.append("request sft_selection paths must be a list")
        else:
            def _norm(items):
                out = []
                for item in items:
                    if not isinstance(item, dict):
                        return None
                    out.append((str(item.get("path", "")).replace("\\", "/").rsplit("/", 1)[-1],
                                str(item.get("sha256", "")).lower(), item.get("records")))
                return sorted(out)
            if _norm(req_paths) != _norm(man_sft["paths"]):
                errors.append("request sft_selection paths/hashes/records do not match manifest")
    for field in ("max_steps", "max_tokens", "max_wall_clock_seconds"):
        value = request[field]
        limit = manifest["budget"][field]
        if not _is_finite_number(value) or float(value) <= 0:
            errors.append(f"request {field} must be finite and positive")
        elif float(value) > float(limit):
            errors.append(f"request {field} exceeds manifest budget ceiling")
    report["consistent"] = not errors
    return report


def synthetic_example() -> dict:
    """Build a synthetic, deterministic, non-production manifest for tests."""
    from .config import ModelConfig
    return {
        "schema": SCHEMA,
        "experiment_id": "G2-PREP-SYNTHETIC-001",
        "source_commit": "31893d89cfe58f261d18774bfc21e7ab0a8967cd",
        "source_tree": "0ea232f1cdf09bf194765fd055a3da22d003f1d8",
        "starting_point": {"mode": "fresh_baseline", "base_checkpoint": None},
        "model_preset": "local_1m",
        "model_config": ModelConfig(
            vocab_size=4096, d_model=128, n_layers=4, n_heads=4, n_kv_heads=1,
            d_ff=344, max_seq_len=256, vision=None,
        ).to_dict(),
        "tokenizer_sha256": "a" * 64,
        "corpus_manifest_sha256": "b" * 64,
        "sft_selection": {
            "mode": "explicit",
            "paths": [{
                "path": "data/sft/balanced_v1/train.jsonl",
                "sha256": "9ab7d998b9a109ef202a5a7594562d60ed0fb47c135ad8de4efab360d879d0af",
                "records": 118,
            }],
            "manifest_sha256": "c" * 64,
            "total_records": 118,
        },
        "sft_weight": 0.05,
        "splits": {"train": "balanced_v1-train", "dev": "balanced_v1-dev", "evaluation": "GEN-EVAL-112-PROPOSED"},
        "random_seed": 42,
        "device": "cpu",
        "runtime_config": {"amp": False, "grad_accum": 1},
        "budget": {"max_steps": 1, "max_tokens": 1024, "max_wall_clock_seconds": 60},
        "checkpoint_root": "runs/g2-prep-synthetic-aborted",
        "output_root": "runs/g2-prep-synthetic-aborted-output",
        "stop_conditions": ["non-finite loss", "budget exceeded", "owner stop"],
        "rollback_reference": "G2-PREP-SYNTHETIC-NO-CHECKPOINT",
        "evaluation_protocol": {
            "id": "GEN-EVAL-112-PROPOSED", "metric_version": METRIC_VERSION,
            "sealed_set_sha256": None,
        },
        "authorization": {"owner_reference": "SYNTHETIC-DRY-RUN", "status": "NOT_AUTHORIZED"},
    }
