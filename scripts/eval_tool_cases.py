"""Pure-Python G3 tool-use evaluation CLI (no PyTorch required).

If --outputs is omitted, reports MODEL_SCORE_NOT_RUN: no checkpoint/inference
was used. With --outputs, scores recorded outputs JSONL (each record needs id
and output_source; label synthetic fixtures explicitly). Emits JSON + Markdown
with numerators and denominators.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_tool_eval():
    name = "genesis_tool_eval_cli"
    spec = importlib.util.spec_from_file_location(name, ROOT / "genesis_model" / "tool_eval.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _sha_files(paths):
    h = hashlib.sha256()
    entries = []
    for p in sorted(Path(x) for x in paths):
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        entries.append({"path": str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p), "sha256": digest})
        h.update(p.name.encode() + b"\0" + bytes.fromhex(digest))
    return h.hexdigest(), entries


def make_markdown(report: dict) -> str:
    lines = [
        "# Genesis tool-use evaluation report", "",
        f"- **Status:** `{report['status']}`",
        f"- **Checkpoint identity:** `{report.get('checkpoint_id', 'NOT_PROVIDED')}`",
        f"- **Output source:** `{', '.join(report.get('output_sources') or ['NONE'])}`",
        f"- **Evaluation-set SHA-256:** `{report['evaluation_set']['sha256']}`",
        f"- **Cases:** {report['evaluation_set']['total_cases']} total; {report.get('cases_scored', 0)} scored",
        "",
    ]
    if report["status"] == "MODEL_SCORE_NOT_RUN":
        lines += ["**No checkpoint/inference runtime was used. This is NOT a model score.**", ""]
    metrics = report.get("metrics") or {}
    if metrics:
        lines += ["| Metric | Numerator | Denominator | Rate |", "|---|---:|---:|---:|"]
        for name, m in metrics.items():
            if isinstance(m, dict):
                lines.append(f"| {name} | {m.get('numerator', 0)} | {m.get('denominator', 0)} | {m.get('rate')} |")
        lines.append("")
    lines += ["## Case results", "", "| Case | Status | Outcome | Task success | Invalid calls |", "|---|---|---|---|---:|"]
    for row in report.get("results", []):
        lines.append(f"| {row['id']} | {row['status']} | {row.get('outcome', '')} | {row.get('task_success')} | {row.get('invalid_calls', 0)} |")
    return "\n".join(lines) + "\n"


def build_report(case_paths, outputs_path=None, checkpoint_id="NOT_PROVIDED") -> dict:
    tool_eval = _load_tool_eval()
    cases = tool_eval.load_cases(case_paths)
    digest, entries = _sha_files(case_paths)
    eval_set = {"sha256": digest, "files": entries, "total_cases": len(cases)}
    if not outputs_path:
        return {
            "status": "MODEL_SCORE_NOT_RUN", "checkpoint_id": checkpoint_id,
            "output_sources": [], "evaluation_set": eval_set, "cases_scored": 0,
            "metrics": None, "results": [], "notes": ["No outputs supplied; no checkpoint or inference runtime was used."],
        }
    outputs = tool_eval.load_outputs(outputs_path)
    result = tool_eval.evaluate(cases, outputs)
    sources = result["output_sources"]
    if not result["cases_scored"]:
        status = "MODEL_SCORE_NOT_RUN"
    elif any(s == "model_generated" for s in sources):
        status = "MODEL_GENERATED_RESULTS"
    else:
        status = "SYNTHETIC_FIXTURE_RESULTS"
    return {
        "status": status, "checkpoint_id": checkpoint_id,
        "output_sources": sources, "evaluation_set": eval_set,
        "cases_scored": result["cases_scored"], "metrics": result["metrics"],
        "results": result["results"],
        "notes": ["Synthetic fixture results are parser/evaluator checks, not model capability.",
                  "No tools, network, model inference or training were executed by this evaluator."],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", required=True)
    ap.add_argument("--outputs", default=None)
    ap.add_argument("--checkpoint-id", default="NOT_PROVIDED")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--out-md", default=None)
    args = ap.parse_args(argv)
    report = build_report(args.cases, args.outputs, args.checkpoint_id)
    text = json.dumps(report, indent=2)
    print(text)
    if args.out_json:
        p = Path(args.out_json); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(text + "\n", encoding="utf-8")
    if args.out_md:
        p = Path(args.out_md); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(make_markdown(report), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
