"""Safe, local-only checkpoint intake inventory/validation command.

Hash/size mode does not import PyTorch and never deserializes the checkpoint.
Structure inspection is explicit (--inspect-structure), loads only from local
CPU with torch.load(weights_only=True), enforces a size ceiling and reports that
weights_only reduces but does not eliminate risk from untrusted files.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MAX_INSPECT_BYTES = 512 * 1024 * 1024


def _load_pure_modules():
    # Avoid executing genesis_model/__init__.py (which imports torch) for the
    # hash-only path and for pure structural validation.
    if "genesis_model" not in sys.modules:
        pkg = types.ModuleType("genesis_model")
        pkg.__path__ = [str(ROOT / "genesis_model")]
        sys.modules["genesis_model"] = pkg
    intake = importlib.import_module("genesis_model.checkpoint_intake")
    integrity = importlib.import_module("genesis_model.eval_integrity")
    return intake, integrity


def build_intake_report(checkpoint: str | Path, *, inspect_structure: bool = False,
                        plan_path: str | Path | None = None,
                        review_attestation_path: str | Path | None = None,
                        max_inspect_bytes: int = DEFAULT_MAX_INSPECT_BYTES) -> dict:
    intake, integrity = _load_pure_modules()
    checkpoint = Path(checkpoint)
    inventory = intake.inventory_checkpoint(checkpoint)
    report = {
        "command": "checkpoint_intake",
        "checkpoint": str(checkpoint),
        "inventory": inventory,
        "status": inventory["status"],
        "torch_used": False,
        "deserialized": False,
        "load_mode": "none (hash/size inventory only)",
        "structure": None,
        "provenance": None,
        "independent_review_verified": False,
        "release_grade": False,
        "release_grade_blocker": "TRUSTED_REVIEW_AUTHENTICATION_UNAVAILABLE",
        "errors": list(inventory.get("errors", [])),
        "risk_note": (
            "Hash/size inventory does not parse the file. Structure inspection, "
            "when requested, uses torch.load(weights_only=True) on local CPU; "
            "weights_only reduces but does not prove an untrusted file is safe."
        ),
    }
    if inventory["status"] != intake.STATUS_HASH_ONLY:
        return report
    if inspect_structure:
        if int(inventory["size_bytes"]) > int(max_inspect_bytes):
            report["status"] = intake.STATUS_NOT_VERIFIED
            report["errors"].append(
                f"checkpoint exceeds structure-inspection size limit "
                f"({inventory['size_bytes']} > {max_inspect_bytes} bytes)"
            )
            return report
        try:
            import torch
        except ImportError:
            report["status"] = intake.STATUS_NOT_VERIFIED
            report["errors"].append("PyTorch unavailable; structure inspection not performed")
            return report
        report["torch_used"] = True
        report["load_mode"] = "torch.load(weights_only=True, map_location='cpu')"
        try:
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        except Exception as exc:  # fail closed with a clear, non-secret error
            report["status"] = intake.STATUS_NOT_VERIFIED
            report["errors"].append(f"checkpoint load failed: {type(exc).__name__}")
            return report
        report["deserialized"] = True
        structure = intake.validate_checkpoint_payload(payload)
        report["structure"] = structure
        if not structure["valid"]:
            report["status"] = intake.STATUS_NOT_VERIFIED
            report["errors"].extend(structure.get("errors", []))
            return report
        if plan_path is None:
            classified = intake.classify_intake(inventory, structure, None)
        else:
            plan_p = Path(plan_path)
            plan, plan_err = integrity.load_training_plan(plan_p)
            plan_sha = integrity.sha256_file(plan_p) if plan_p.exists() else None
            review = None
            if review_attestation_path is not None:
                try:
                    review = json.loads(Path(review_attestation_path).read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:
                    report["status"] = intake.STATUS_NOT_VERIFIED
                    report["errors"].append(
                        f"unreadable review attestation: {type(exc).__name__}"
                    )
                    return report
            provenance = integrity.contamination_report(
                {}, plan, plan_err, plan_sha256=plan_sha,
                checkpoint_meta=payload["meta"], review_attestation=review,
            )
            report["provenance"] = provenance
            if plan_err:
                report["status"] = intake.STATUS_NOT_VERIFIED
                report["errors"].append(plan_err)
                report["provenance_status"] = provenance["status"]
                return report
            classified = intake.classify_intake(inventory, structure, provenance)
        report["status"] = classified["status"]
        report["errors"].extend(classified.get("errors", []))
        if classified.get("provenance_unverified_reason"):
            report["provenance_unverified_reason"] = classified["provenance_unverified_reason"]
        report["checkpoint_binding_verified"] = classified.get("checkpoint_binding_verified", False)
        report["independent_review_verified"] = False
        report["release_grade"] = False
        report["release_grade_blocker"] = classified.get("release_grade_blocker")
        if report["provenance"] is not None:
            report["release_grade_blocker"] = report["provenance"].get(
                "release_grade_blocker", "TRUSTED_REVIEW_AUTHENTICATION_UNAVAILABLE"
            )
        return report
    report["status"] = intake.STATUS_HASH_ONLY
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--inspect-structure", action="store_true",
                        help="explicit local CPU torch.load(weights_only=True) structural validation")
    parser.add_argument("--plan", default=None,
                        help="optional local_plan.json for checkpoint-binding provenance")
    parser.add_argument("--review-attestation", default=None,
                        help="optional review record; hash consistency only, never authenticated here")
    parser.add_argument("--max-inspect-bytes", type=int, default=DEFAULT_MAX_INSPECT_BYTES)
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args(argv)
    report = build_intake_report(
        args.checkpoint,
        inspect_structure=args.inspect_structure,
        plan_path=args.plan,
        review_attestation_path=args.review_attestation,
        max_inspect_bytes=args.max_inspect_bytes,
    )
    text = json.dumps(report, indent=2)
    print(text)
    if args.out_json:
        out = Path(args.out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    return 0 if report["status"] != "NOT_VERIFIED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
