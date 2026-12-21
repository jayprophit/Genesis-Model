"""Pure-stdlib verification for G2 base-corpus/shard training data manifests.

The G2 training path must never silently use DEFAULT_CORPUS, bundled seed text
or synthetic shape captions. A manifest records the declared training split,
exact source/tokenizer/shard hashes and any explicitly declared synthetic
components. All validation happens before training output directories or model
state are created.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Sequence

SCHEMA = "genesis-training-data-manifest/v1"
SPLIT_ROLE = "train"
_SYNTHETIC_COMPONENTS = {"synthetic_vision_captions"}
_SPLIT_REJECT_WORDS = {"dev", "test", "eval", "evaluation", "validation"}
_HEX64 = re.compile(r"^[0-9a-fA-F]{64}$")


class DataProvenanceError(ValueError):
    """Raised when G2 base data provenance is missing or inconsistent."""


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _nonnegative_int(value: Any) -> bool:
    return _is_int(value) and value >= 0


def _positive_int(value: Any) -> bool:
    return _is_int(value) and value > 0


def _is_hex64(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEX64.match(value))


def _nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def shard_corpus_digest(path: str | Path) -> str:
    p = Path(path)
    digest = hashlib.sha256()
    digest.update(p.name.encode("utf-8"))
    with p.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve(path: str | Path, root: Path) -> Path:
    p = Path(path)
    if not p.is_absolute():
        p = root / p
    return p.resolve()


def _is_eval_path(path: str | Path, root: Path) -> bool:
    p = _resolve(path, root)
    eval_dir = (root / "data" / "eval").resolve()
    if p == eval_dir or eval_dir in p.parents:
        return True
    norm = str(path).replace("\\", "/").lower()
    return "/data/eval/" in f"/{norm.lstrip('/')}" or norm.startswith("data/eval/")


def _validate_sources(manifest: dict, root: Path) -> list[dict]:
    sources = manifest.get("sources")
    if not isinstance(sources, list) or not sources:
        raise DataProvenanceError("data manifest sources must be a non-empty list")
    verified = []
    seen_paths = set()
    seen_hashes = set()
    evaluation_hashes = [h.lower() for h in manifest.get("evaluation_hashes", [])]
    for i, entry in enumerate(sources):
        if not isinstance(entry, dict) or set(entry) != {"path", "sha256", "bytes"}:
            raise DataProvenanceError(f"data manifest source {i} needs exact path, sha256 and bytes fields")
        if not _nonempty_str(entry["path"]):
            raise DataProvenanceError(f"data manifest source {i} path must be non-empty")
        if _is_eval_path(entry["path"], root):
            raise DataProvenanceError(f"data manifest source {i} references forbidden data/eval path")
        if not _is_hex64(entry["sha256"]):
            raise DataProvenanceError(f"data manifest source {i} sha256 must be 64-hex")
        if not _nonnegative_int(entry["bytes"]):
            raise DataProvenanceError(f"data manifest source {i} bytes must be a non-negative integer")
        resolved = _resolve(entry["path"], root)
        if resolved in seen_paths:
            raise DataProvenanceError(f"data manifest source {i} duplicates another path")
        seen_paths.add(resolved)
        digest = entry["sha256"].lower()
        if digest in seen_hashes:
            raise DataProvenanceError(f"data manifest source {i} duplicates another content hash")
        seen_hashes.add(digest)
        if digest in evaluation_hashes:
            raise DataProvenanceError(f"data manifest source {i} content hash matches an evaluation hash")
        if not resolved.is_file():
            raise DataProvenanceError(f"data manifest source {i} file not found: {resolved}")
        actual_sha = sha256_file(resolved)
        if actual_sha != digest:
            raise DataProvenanceError(f"data manifest source {i} content SHA-256 mismatch: {resolved}")
        actual_bytes = resolved.stat().st_size
        if actual_bytes != entry["bytes"]:
            raise DataProvenanceError(
                f"data manifest source {i} byte size mismatch: expected {entry['bytes']}, got {actual_bytes}"
            )
        verified.append({"path": str(entry["path"]), "resolved_path": str(resolved),
                         "sha256": digest, "bytes": actual_bytes})
    return verified


def validate_training_data_manifest(
    manifest_path: str | Path,
    *,
    corpus_paths: Sequence[str | Path] | None = None,
    shard_path: str | Path | None = None,
    tokenizer_path: str | Path | None = None,
    training_split_id: str | None = None,
    root: str | Path | None = None,
    model_has_vision: bool = False,
    vision_weight: float = 0.0,
    allow_synthetic_vision_captions: bool = False,
) -> dict:
    """Strictly validate the declared G2 base data selection; raise on failure."""
    root_path = Path(root).resolve() if root is not None else Path(__file__).resolve().parents[1]
    manifest_p = _resolve(manifest_path, root_path)
    if not manifest_p.is_file():
        raise DataProvenanceError(f"training data manifest not found: {manifest_p}")
    try:
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DataProvenanceError(
            f"unreadable/malformed training data manifest {manifest_p}: {type(exc).__name__}"
        ) from exc
    if not isinstance(manifest, dict):
        raise DataProvenanceError("training data manifest must be an object")
    allowed_keys = {
        "schema", "split_id", "split_role", "tokenizer_sha256", "source_mode",
        "sources", "shard", "synthetic_components", "evaluation_hashes", "excluded_files",
    }
    required_keys = {
        "schema", "split_id", "split_role", "tokenizer_sha256", "source_mode",
        "sources", "synthetic_components", "evaluation_hashes",
    }
    missing = sorted(required_keys - set(manifest))
    unknown = sorted(set(manifest) - allowed_keys)
    if missing:
        raise DataProvenanceError("training data manifest missing fields: " + ", ".join(missing))
    if unknown:
        raise DataProvenanceError("training data manifest has unknown fields: " + ", ".join(unknown))
    if manifest["schema"] != SCHEMA:
        raise DataProvenanceError(f"training data manifest schema must be {SCHEMA}")
    split_id = manifest["split_id"]
    if not _nonempty_str(split_id):
        raise DataProvenanceError("training data manifest split_id must be non-empty")
    if any(part in _SPLIT_REJECT_WORDS for part in re.split(r"[^a-z0-9]+", split_id.lower())):
        raise DataProvenanceError("training data manifest split_id must identify a training split")
    if training_split_id is not None and training_split_id != split_id:
        raise DataProvenanceError(
            f"training split identity mismatch: requested {training_split_id!r}, manifest {split_id!r}"
        )
    if manifest["split_role"] != SPLIT_ROLE:
        raise DataProvenanceError("training data manifest split_role must be 'train'")
    if not _is_hex64(manifest["tokenizer_sha256"]):
        raise DataProvenanceError("training data manifest tokenizer_sha256 must be 64-hex")
    if tokenizer_path is None or not str(tokenizer_path).strip():
        raise DataProvenanceError("explicit tokenizer_path is required for verified training data")
    tokenizer_p = _resolve(tokenizer_path, root_path)
    if not tokenizer_p.is_file():
        raise DataProvenanceError(f"tokenizer file not found: {tokenizer_p}")
    tokenizer_sha = sha256_file(tokenizer_p)
    if tokenizer_sha != manifest["tokenizer_sha256"].lower():
        raise DataProvenanceError("tokenizer SHA-256 does not match training data manifest")

    evaluation_hashes = manifest.get("evaluation_hashes")
    if not isinstance(evaluation_hashes, list) or not all(_is_hex64(h) for h in evaluation_hashes):
        raise DataProvenanceError("training data manifest evaluation_hashes must be a list of 64-hex hashes")
    excluded = manifest.get("excluded_files", [])
    if not isinstance(excluded, list) or not all(_nonempty_str(x) for x in excluded):
        raise DataProvenanceError("training data manifest excluded_files must be a list of strings")
    excluded_resolved = {_resolve(x, root_path) for x in excluded}
    synthetic = manifest.get("synthetic_components")
    if not isinstance(synthetic, list) or not all(isinstance(x, str) and x in _SYNTHETIC_COMPONENTS for x in synthetic):
        raise DataProvenanceError("training data manifest synthetic_components is invalid")

    mode = manifest["source_mode"]
    if mode not in ("shard", "raw_corpus"):
        raise DataProvenanceError("training data manifest source_mode must be shard or raw_corpus")
    if model_has_vision and vision_weight > 0:
        if not allow_synthetic_vision_captions:
            raise DataProvenanceError(
                "synthetic vision captions are disabled; set allow_synthetic_vision_captions=True "
                "and declare synthetic_vision_captions in the data manifest"
            )
        if "synthetic_vision_captions" not in synthetic:
            raise DataProvenanceError("synthetic vision captions are not declared in data manifest")
    elif allow_synthetic_vision_captions and "synthetic_vision_captions" not in synthetic:
        raise DataProvenanceError("synthetic vision captions allowed but not declared in data manifest")

    sources_report = _validate_sources(manifest, root_path)
    source_resolved = {Path(s["resolved_path"]) for s in sources_report}
    shard_report = None
    if mode == "shard":
        if shard_path is None or not str(shard_path).strip():
            raise DataProvenanceError("shard source_mode requires an explicit shard_path")
        if corpus_paths:
            raise DataProvenanceError("contradictory data selection: shard_path and corpus_paths both supplied")
        shard = manifest.get("shard")
        if not isinstance(shard, dict) or set(shard) != {"sha256", "corpus_digest", "token_count"}:
            raise DataProvenanceError("shard manifest needs exact sha256, corpus_digest and token_count")
        if not _is_hex64(shard["sha256"]) or not _is_hex64(shard["corpus_digest"]):
            raise DataProvenanceError("shard hashes must be 64-hex SHA-256")
        if not _positive_int(shard["token_count"]):
            raise DataProvenanceError("shard token_count must be a positive integer")
        shard_p = _resolve(shard_path, root_path)
        if not shard_p.is_file():
            raise DataProvenanceError(f"shard file not found: {shard_p}")
        actual_shard_sha = sha256_file(shard_p)
        if actual_shard_sha != shard["sha256"].lower():
            raise DataProvenanceError("shard SHA-256 does not match data manifest")
        actual_corpus_digest = shard_corpus_digest(shard_p)
        if actual_corpus_digest != shard["corpus_digest"].lower():
            raise DataProvenanceError("shard corpus digest does not match data manifest")
        actual_tokens = shard_p.stat().st_size // 4
        if actual_tokens != shard["token_count"]:
            raise DataProvenanceError(
                f"shard token_count mismatch: manifest {shard['token_count']}, actual {actual_tokens}"
            )
        shard_report = {"path": str(shard_p), "sha256": actual_shard_sha,
                        "corpus_digest": actual_corpus_digest, "token_count": actual_tokens}
    else:
        if shard_path:
            raise DataProvenanceError("contradictory data selection: raw_corpus mode with shard_path")
        if "shard" in manifest and manifest["shard"] is not None:
            raise DataProvenanceError("raw_corpus manifest must not include shard fields")
        if not corpus_paths:
            raise DataProvenanceError("raw_corpus mode requires explicit corpus_paths")
        actual_sources = [_resolve(p, root_path) for p in list(corpus_paths)]
        if len(set(actual_sources)) != len(actual_sources):
            raise DataProvenanceError("explicit corpus_paths contain duplicate paths")
        manifest_sources = {Path(s["resolved_path"]) for s in sources_report}
        if set(actual_sources) != manifest_sources:
            raise DataProvenanceError("explicit corpus_paths do not match data manifest sources")
    if excluded_resolved & source_resolved:
        raise DataProvenanceError("data manifest sources overlap excluded held-out files")
    return {
        "schema": "genesis-training-data-selection/v1",
        "valid": True,
        "manifest": str(manifest_p),
        "manifest_sha256": sha256_file(manifest_p),
        "split_id": split_id,
        "split_role": SPLIT_ROLE,
        "source_mode": mode,
        "sources_verified": len(sources_report),
        "sources": sources_report,
        "tokenizer_path": str(tokenizer_p),
        "tokenizer_sha256": tokenizer_sha,
        "shard": shard_report,
        "synthetic_components": list(synthetic),
        "evaluation_hashes_count": len(evaluation_hashes),
        "evaluation_exclusion_verified": True,
        "source_provenance_verified": True,
    }
