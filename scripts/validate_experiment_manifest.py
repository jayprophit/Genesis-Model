"""Validate an immutable genesis-experiment-manifest/v1 and print a dry run.

This script never trains, allocates GPU/CPU budgets, downloads data or treats a
manifest as authorization. Pure stdlib; no PyTorch import.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_pure_manifest_module():
    if "genesis_model" not in sys.modules:
        pkg = types.ModuleType("genesis_model")
        pkg.__path__ = [str(ROOT / "genesis_model")]
        sys.modules["genesis_model"] = pkg
    return importlib.import_module("genesis_model.experiment_manifest")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=None, help="path to JSON manifest; omit for built-in synthetic example")
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args(argv)
    mod = _load_pure_manifest_module()
    if args.manifest:
        try:
            manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise SystemExit(f"unreadable/malformed manifest: {type(exc).__name__}") from exc
    else:
        manifest = mod.synthetic_example()
    report = mod.deterministic_dry_run(manifest)
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if args.out_json:
        out = Path(args.out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
