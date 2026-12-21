"""Pure-stdlib validation for explicit SFT dataset selection.

The future G2 training path must never silently select historical SFT data or
fall back to built-in demo records.  This module verifies an explicitly chosen
JSONL dataset against an explicit SHA-256 manifest, counts real records and
refuses evaluation/dev paths as training input.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Sequence

DEFAULT_EXPLICIT_SFT_WEIGHT = 0.05
_SPLIT_REJECT_WORDS = {"dev", "test", "eval", "evaluation", "validation"}
_HEX64 = re.compile(r"^[0-9a-fA-F]{64}$")


class SFTValidationError(ValueError):
    """Raised when explicit SFT selection or validation fails."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_hex64(value) -> bool:
    return isinstance(value, str) and bool(_HEX64.match(value))


def _is_nonneg_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _validate_records(path: Path) -> int:
    count = 0
    with path.open("r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError as exc:
                raise SFTValidationError(f"{path}:{lineno}: invalid JSON ({exc})") from exc
            if not isinstance(record, dict):
                raise SFTValidationError(f"{path}:{lineno}: record must be an object")
            messages = record.get("messages")
            if not isinstance(messages, list) or not messages:
                raise SFTValidationError(f"{path}:{lineno}: messages must be a non-empty list")
            for mi, message in enumerate(messages):
                if not isinstance(message, dict):
                    raise SFTValidationError(f"{path}:{lineno}: message {mi} must be an object")
                if not isinstance(message.get("role"), str) or not message["role"].strip():
                    raise SFTValidationError(f"{path}:{lineno}: message {mi} needs role")
                if not isinstance(message.get("content"), str):
                    raise SFTValidationError(f"{path}:{lineno}: message {mi} needs string content")
            if "tools" in record and not isinstance(record["tools"], list):
                raise SFTValidationError(f"{path}:{lineno}: tools must be a list when present")
            count += 1
    if count == 0:
        raise SFTValidationError(f"{path}: SFT dataset contains no records")
    return count


def _manifest_entry(manifest: dict, path: Path, manifest_path: Path) -> dict:
    files = manifest.get("files")
    if isinstance(files, dict):
        entry = files.get(path.name)
        if entry is None:
            raise SFTValidationError(
                f"{manifest_path}: manifest has no file entry for {path.name}"
            )
        if not isinstance(entry, dict):
            raise SFTValidationError(
                f"{manifest_path}: manifest entry for {path.name} must be an object"
            )
        return entry
    if "sha256" in manifest:
        return manifest
    raise SFTValidationError(
        f"{manifest_path}: manifest has neither files map nor top-level sha256"
    )


def _validate_manifest(manifest_path: Path) -> dict:
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise SFTValidationError(f"SFT manifest not found: {manifest_path}") from exc
    except (OSError, ValueError) as exc:
        raise SFTValidationError(
            f"unreadable/malformed SFT manifest {manifest_path}: {type(exc).__name__}"
        ) from exc
    if not isinstance(manifest, dict):
        raise SFTValidationError(f"{manifest_path}: manifest must be an object")
    if "schema" in manifest and not isinstance(manifest["schema"], str):
        raise SFTValidationError(f"{manifest_path}: manifest schema must be a string")
    files = manifest.get("files")
    if files is not None:
        if not isinstance(files, dict) or not files:
            raise SFTValidationError(f"{manifest_path}: files must be a non-empty object")
        total = 0
        for name, entry in files.items():
            if not isinstance(name, str) or not name:
                raise SFTValidationError(f"{manifest_path}: invalid file name in manifest")
            if not isinstance(entry, dict):
                raise SFTValidationError(f"{manifest_path}: entry {name} must be an object")
            if not _is_hex64(entry.get("sha256")):
                raise SFTValidationError(f"{manifest_path}: entry {name} missing valid sha256")
            if not _is_nonneg_int(entry.get("records")):
                raise SFTValidationError(f"{manifest_path}: entry {name} missing valid records count")
            total += entry["records"]
        if "records_total" in manifest:
            if not _is_nonneg_int(manifest["records_total"]) or manifest["records_total"] != total:
                raise SFTValidationError(
                    f"{manifest_path}: records_total does not equal sum of file records"
                )
    return manifest


def validate_sft_selection(paths: Sequence[str | Path], manifest_path: str | Path,
                           *, root: str | Path | None = None) -> dict:
    """Validate explicit SFT paths against one manifest; raise on any mismatch."""
    if isinstance(paths, (str, Path)):
        raise SFTValidationError("SFT selection requires an explicit sequence of paths")
    paths = list(paths or [])
    if not paths:
        raise SFTValidationError("explicit SFT selection requires at least one path")
    if not manifest_path:
        raise SFTValidationError("explicit SFT selection requires a manifest path")
    root_path = Path(root).resolve() if root is not None else Path(__file__).resolve().parents[1]
    eval_dir = (root_path / "data" / "eval").resolve()
    manifest_p = Path(manifest_path)
    if not manifest_p.is_absolute():
        manifest_p = root_path / manifest_p
    manifest_p = manifest_p.resolve()
    if not manifest_p.is_file():
        raise SFTValidationError(f"SFT manifest not found: {manifest_p}")
    manifest = _validate_manifest(manifest_p)
    manifest_sha = _sha256_file(manifest_p)

    entries = []
    seen = set()
    total_records = 0
    for raw_path in paths:
        p = Path(raw_path)
        if not p.is_absolute():
            p = root_path / p
        p = p.resolve()
        if p in seen:
            raise SFTValidationError(f"duplicate SFT selection path: {p}")
        seen.add(p)
        if p == eval_dir or eval_dir in p.parents:
            raise SFTValidationError(f"refusing data/eval path as training input: {p}")
        words = set(re.split(r"[^a-z0-9]+", p.stem.lower())) - {""}
        if words & _SPLIT_REJECT_WORDS:
            raise SFTValidationError(
                f"refusing non-training SFT split name for training input: {p.name}"
            )
        if not p.is_file():
            raise SFTValidationError(f"SFT dataset not found: {p}")
        manifest_entry = _manifest_entry(manifest, p, manifest_p)
        split = manifest_entry.get("split")
        if split is not None and split != "train":
            raise SFTValidationError(
                f"refusing SFT manifest split {split!r} as training input: {p.name}"
            )
        actual_sha = _sha256_file(p)
        expected_sha = str(manifest_entry["sha256"]).lower()
        if actual_sha != expected_sha:
            raise SFTValidationError(
                f"SFT content SHA-256 mismatch for {p}: expected {expected_sha}, got {actual_sha}"
            )
        records = _validate_records(p)
        expected_records = manifest_entry["records"]
        if records != expected_records:
            raise SFTValidationError(
                f"SFT record count mismatch for {p}: expected {expected_records}, got {records}"
            )
        entries.append({
            "path": str(p),
            "name": p.name,
            "size_bytes": p.stat().st_size,
            "sha256": actual_sha,
            "records": records,
            "split": "train",
            "manifest": str(manifest_p),
            "manifest_sha256": manifest_sha,
            "manifest_verified": True,
        })
        total_records += records
    return {
        "schema": "genesis-sft-selection/v1",
        "mode": "explicit",
        "paths": entries,
        "total_records": total_records,
        "manifest": str(manifest_p),
        "manifest_sha256": manifest_sha,
        "training_eval_exclusion_verified": True,
        "training_dev_split_verified": True,
    }


def resolve_training_sft_selection(*, no_sft: bool, sft_paths: Sequence[str | Path] | None,
                                   sft_manifest: str | Path | None,
                                   effective_weight: float = DEFAULT_EXPLICIT_SFT_WEIGHT,
                                   root: str | Path | None = None) -> dict:
    """Apply explicit mode rules for local training drivers."""
    paths = list(sft_paths or [])
    if not isinstance(effective_weight, (int, float)) or isinstance(effective_weight, bool) or not math.isfinite(float(effective_weight)):
        raise SFTValidationError("effective SFT weight must be finite")
    if no_sft:
        if paths or sft_manifest is not None:
            raise SFTValidationError(
                "contradictory SFT settings: --no-sft cannot be combined with --sft-path/--sft-manifest"
            )
        return {
            "schema": "genesis-sft-selection/v1",
            "mode": "none",
            "paths": [],
            "total_records": 0,
            "manifest": None,
            "manifest_sha256": None,
            "effective_weight": 0.0,
            "training_eval_exclusion_verified": True,
            "training_dev_split_verified": True,
        }
    if not paths:
        raise SFTValidationError("explicit SFT selection required: use --no-sft or --sft-path with --sft-manifest")
    if sft_manifest is None or str(sft_manifest).strip() == "":
        raise SFTValidationError("explicit SFT selection requires --sft-manifest")
    if float(effective_weight) <= 0:
        raise SFTValidationError("explicit SFT selection requires positive effective SFT weight")
    report = validate_sft_selection(paths, sft_manifest, root=root)
    report["effective_weight"] = float(effective_weight)
    return report
