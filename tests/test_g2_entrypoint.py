"""CPU PyTorch tests for local_train.py preflight refusal and read-only dry-run."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("genesis_local_train_entry_test", ROOT / "scripts" / "local_train.py")
local_train = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = local_train
_SPEC.loader.exec_module(local_train)


def _invoke(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["local_train.py", *args])
    return local_train.main()


def _snapshot(root: Path) -> dict:
    return {
        str(p.relative_to(root)): p.read_bytes()
        for p in sorted(root.rglob("*")) if p.is_file()
    }


def test_refused_g2_does_not_create_output_directory(monkeypatch, tmp_path):
    src = tmp_path / "corpus.txt"
    src.write_text("explicit approved training text", encoding="utf-8")
    out = tmp_path / "desired-output"
    with pytest.raises(SystemExit, match="G2 training refused before file preparation"):
        _invoke(monkeypatch, "--corpus", str(src), "--no-sft", "--out", str(out))
    assert not out.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["corpus.txt"]


def test_refused_g2_preserves_existing_artifacts_byte_identical(monkeypatch, tmp_path):
    src = tmp_path / "corpus.txt"
    src.write_text("explicit approved training text", encoding="utf-8")
    out = tmp_path / "existing-run"
    out.mkdir()
    sentinels = {
        "tokenizer.json": b"ORIGINAL TOKENIZER",
        "corpus.bin": b"ORIGINAL SHARD BYTES",
        "shard_manifest.json": b'{"original": true}\n',
        "local_plan.json": b'{"original_plan": true}\n',
        "genesis.pt": b"ORIGINAL CHECKPOINT SENTINEL",
    }
    for name, data in sentinels.items():
        (out / name).write_bytes(data)
    before = _snapshot(tmp_path)
    with pytest.raises(SystemExit, match="G2 training refused before file preparation"):
        _invoke(monkeypatch, "--corpus", str(src), "--no-sft", "--out", str(out))
    assert _snapshot(tmp_path) == before
    for name, data in sentinels.items():
        assert (out / name).read_bytes() == data


def test_refused_g2_does_not_modify_existing_run_when_args_would_prepare(monkeypatch, tmp_path):
    src = tmp_path / "corpus.txt"
    src.write_text("explicit approved training text", encoding="utf-8")
    out = tmp_path / "reuse-run"
    out.mkdir()
    for name, data in {"tokenizer.json": b"OLD", "corpus.bin": b"OLD", "shard_manifest.json": b"OLD"}.items():
        (out / name).write_bytes(data)
    before = _snapshot(tmp_path)
    with pytest.raises(SystemExit, match="G2 training refused before file preparation"):
        _invoke(
            monkeypatch, "--corpus", str(src), "--no-sft", "--out", str(out),
            "--reuse", "--trust-shard", "--training-split-id", "approved-train",
            "--experiment-manifest", "claimed-manifest.json",
        )
    assert _snapshot(tmp_path) == before


def test_read_only_dry_run_reports_without_writing_or_creating_output(monkeypatch, tmp_path, capsys):
    src = tmp_path / "corpus.txt"
    src.write_text("explicit approved training text", encoding="utf-8")
    out = tmp_path / "dry-run-output"
    before = _snapshot(tmp_path)
    rc = _invoke(monkeypatch, "--corpus", str(src), "--no-sft", "--out", str(out), "--dry-run")
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "DRY_RUN_VALIDATION_ONLY"
    assert report["files_written"] is False
    assert report["tokenizer_trained"] is False
    assert report["shard_created"] is False
    assert report["training_started"] is False
    assert report["training_authorized"] is False
    assert report["authorization_effective"] is False
    assert not out.exists()
    assert _snapshot(tmp_path) == before


def test_read_only_dry_run_preserves_existing_artifacts(monkeypatch, tmp_path, capsys):
    src = tmp_path / "corpus.txt"
    src.write_text("explicit approved training text", encoding="utf-8")
    out = tmp_path / "existing-dry"
    out.mkdir()
    (out / "tokenizer.json").write_bytes(b"KEEP-TOKENIZER")
    (out / "corpus.bin").write_bytes(b"KEEP-SHARD")
    (out / "genesis.pt").write_bytes(b"KEEP-CHECKPOINT")
    before = _snapshot(tmp_path)
    rc = _invoke(monkeypatch, "--corpus", str(src), "--no-sft", "--out", str(out), "--dry-run")
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "DRY_RUN_VALIDATION_ONLY"
    assert _snapshot(tmp_path) == before
