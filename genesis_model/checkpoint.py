"""Checkpoint format and safe loading.

A Genesis checkpoint is a single file containing:
  * format version
  * model config
  * tokenizer (merges + special-token layout)
  * state dict
  * training provenance (steps, tokens, corpus digest, code version)

Loading uses weights_only=True so a checkpoint cannot execute arbitrary Python.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from .checkpoint_intake import STATUS_STRUCTURE_VALIDATED, validate_checkpoint_payload
from .config import ModelConfig
from .model import GenesisModel
from .tokenizer import Tokenizer

FORMAT_VERSION = 1


@dataclass
class CheckpointMeta:
    name: str = "genesis"
    version: str = "0.1.0"
    created_at: float = field(default_factory=time.time)
    steps: int = 0
    tokens_seen: int = 0
    corpus_sha256: str = ""
    training_plan_sha256: str = ""
    training_history: list[dict] = field(default_factory=list)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "created_at": self.created_at,
            "steps": self.steps,
            "tokens_seen": self.tokens_seen,
            "corpus_sha256": self.corpus_sha256,
            "training_plan_sha256": self.training_plan_sha256,
            "training_history": self.training_history,
            "notes": self.notes,
        }


def corpus_digest(paths: list[str | Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(p) for p in paths):
        digest.update(path.name.encode("utf-8"))
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
    return digest.hexdigest()


def save_checkpoint(
    path: str | Path,
    model: GenesisModel,
    tokenizer: Tokenizer,
    meta: CheckpointMeta,
    optimizer: torch.optim.Optimizer | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if model.config.vocab_size != tokenizer.vocab_size:
        raise ValueError(
            "cannot save checkpoint: tokenizer vocabulary size "
            f"({tokenizer.vocab_size}) != model vocab_size ({model.config.vocab_size})"
        )
    payload = {
        "format_version": FORMAT_VERSION,
        "config": model.config.to_dict(),
        "tokenizer": tokenizer.to_dict(),
        "state_dict": model.state_dict(),
        "meta": meta.to_dict(),
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    validation = validate_checkpoint_payload(payload)
    if not validation["valid"]:
        raise ValueError(
            "cannot save invalid checkpoint payload: "
            + "; ".join(validation["errors"])
        )
    torch.save(payload, path)
    return path


def _validated_payload(path: str | Path, map_location: str | torch.device = "cpu"):
    payload = torch.load(path, map_location=map_location, weights_only=True)
    validation = validate_checkpoint_payload(payload)
    if not validation["valid"]:
        raise ValueError(
            "invalid checkpoint payload: " + "; ".join(validation["errors"])
        )
    return payload, validation


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu"):
    payload, _validation = _validated_payload(path, map_location=map_location)
    if payload.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"unsupported checkpoint format {payload.get('format_version')}")
    config = ModelConfig.from_dict(payload["config"])
    tokenizer = Tokenizer.from_dict(payload["tokenizer"])
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError(
            "checkpoint tokenizer vocabulary size "
            f"({tokenizer.vocab_size}) != model vocab_size ({config.vocab_size})"
        )
    model = GenesisModel(config)
    try:
        model.load_state_dict(payload["state_dict"], strict=True)
    except RuntimeError as exc:
        raise ValueError(f"checkpoint state_dict is incompatible with config: {exc}") from exc
    model.eval()
    meta = CheckpointMeta(**payload["meta"])
    return model, tokenizer, meta


def load_optimizer_state(
    path: str | Path, map_location: str | torch.device = "cpu"
) -> dict[str, Any] | None:
    """Load only the optimiser state from a validated checkpoint.

    ``weights_only=True`` is kept here as well.  This reduces the chance of
    arbitrary code execution but is not a claim that an untrusted file is
    risk-free; verify hashes and provenance before loading.
    """
    payload, _validation = _validated_payload(path, map_location=map_location)
    state = payload.get("optimizer")
    return state if isinstance(state, dict) else None


def inspect_checkpoint(path: str | Path) -> dict[str, Any]:
    """Inspect a checkpoint with PyTorch weights_only=True on local CPU.

    This deserializes tensors and is therefore not a metadata-only operation.
    Callers must hash the file first and treat unknown files as untrusted.
    """
    payload, validation = _validated_payload(path, map_location="cpu")
    config = ModelConfig.from_dict(payload["config"])
    state = payload["state_dict"]
    if not all(torch.is_tensor(value) for value in state.values()):
        raise ValueError("checkpoint state_dict contains non-tensor values")
    return {
        "format_version": payload.get("format_version"),
        "config": config.to_dict(),
        "parameters": sum(v.numel() for v in state.values()),
        "meta": payload["meta"],
        "size_bytes": Path(path).stat().st_size,
        "structure_status": STATUS_STRUCTURE_VALIDATED,
        "model_vocab_size": config.vocab_size,
        "tokenizer_vocab_size": validation.get("tokenizer_vocab_size"),
        "load_mode": "torch.load(weights_only=True, map_location='cpu')",
        "risk_note": (
            "weights_only=True reduces deserialization risk but does not prove "
            "an untrusted checkpoint is safe; verify hashes and provenance first"
        ),
    }


def write_manifest(path: str | Path, **fields: Any) -> None:
    Path(path).write_text(json.dumps(fields, indent=2, sort_keys=True), encoding="utf-8")
