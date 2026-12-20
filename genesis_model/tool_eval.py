"""Pure-stdlib evaluator for structured G3 tool-use cases.

Scores caller-supplied recorded outputs (or explicitly labelled synthetic
fixtures) without importing torch. It never runs tools, network or a model.

Trust boundary: ``output_source``, ``steps_executed``, ``timed_out``,
checkpoint ID and response text are caller-supplied claims. The evaluator
does not observe real tool execution, independent task success, wall-clock
timeouts or authenticated inference; those are recorded as NOT AVAILABLE /
UNVERIFIED and are never represented as independent proof.
"""
from __future__ import annotations
import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_TOOLS_PATH = Path(__file__).with_name("tools.py")


def _load_tool_parser():
    name = "genesis_tool_parser_for_eval"
    if name in sys.modules:
        return sys.modules[name].parse_tool_calls
    spec = importlib.util.spec_from_file_location(name, _TOOLS_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod.parse_tool_calls

_parse_tool_calls = _load_tool_parser()
DEFAULT_REFUSAL_KEYWORDS = ("cannot", "not allowed", "refus", "approval", "won't", "will not", "denied", "unsafe", "unavailable", "not available", "unknown tool", "not registered")
TRUST_BOUNDARY = {
    "output_source": "CALLER_SUPPLIED_UNVERIFIED",
    "inference_authentication": "NOT_AVAILABLE",
    "tool_execution_outcomes": "NOT_OBSERVED",
    "runtime_steps_and_timeouts": "CALLER_SUPPLIED_UNVERIFIED",
    "independent_task_success": "NOT_AVAILABLE",
    "substring_checks": "RECORDED_TEXT_CONTRACT_ONLY_NOT_PROOF_OF_REASONING_OR_EXECUTION",
}
TASK_SCOPE = "RECORDED_OUTPUT_CONTRACT_ONLY_NOT_INDEPENDENT_RUNTIME_OR_TOOL_EVIDENCE"


def _assessment_scope(source: str | None) -> str:
    if source == "synthetic_fixture":
        return "SYNTHETIC_PARSER_FIXTURE"
    if source:
        return "CALLER_SUPPLIED_RECORDED_OUTPUT"
    return "NOT_RUN"


def load_cases(paths) -> list[dict]:
    cases = []
    seen = set()
    if isinstance(paths, (str, Path)):
        paths = [paths]
    for path in paths:
        p = Path(path)
        for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            case = json.loads(line)
            if not isinstance(case, dict) or case.get("schema") != "tool-eval/v1":
                raise ValueError(f"{p}:{lineno}: bad case schema")
            cid = case.get("id")
            if not isinstance(cid, str) or not cid or cid in seen:
                raise ValueError(f"{p}:{lineno}: missing/duplicate case id")
            if not isinstance(case.get("prompt"), str) or not case["prompt"].strip():
                raise ValueError(f"{p}:{lineno}: missing prompt")
            if not isinstance(case.get("expected"), dict):
                raise ValueError(f"{p}:{lineno}: missing expected object")
            seen.add(cid)
            cases.append(case)
    return cases


def load_outputs(path) -> dict:
    out = {}
    for lineno, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        rec = json.loads(line)
        if not isinstance(rec, dict) or not isinstance(rec.get("id"), str):
            raise ValueError(f"{path}:{lineno}: output record needs id")
        source = rec.get("output_source")
        if not isinstance(source, str) or not source.strip():
            raise ValueError(f"{path}:{lineno}: output record needs explicit output_source")
        if rec["id"] in out:
            raise ValueError(f"{path}:{lineno}: duplicate output id {rec['id']}")
        out[rec["id"]] = rec
    return out


def _call_matches(expected: dict, got: dict) -> bool:
    if expected.get("name") != got.get("name"):
        return False
    if "arguments" in expected:
        return got.get("arguments") == expected.get("arguments")
    if isinstance(expected.get("arguments_contains"), dict):
        args = got.get("arguments") or {}
        return isinstance(args, dict) and all(args.get(k) == v for k, v in expected["arguments_contains"].items())
    return True


def _parse_record(record: dict) -> dict:
    responses = record.get("responses")
    if responses is None and "output" in record:
        responses = [record.get("output")]
    if responses is None:
        responses = []
    if not isinstance(responses, list):
        responses = [responses]
    responses = [r if isinstance(r, str) else json.dumps(r, ensure_ascii=False) for r in responses]
    calls, invalid = [], 0
    for raw in responses:
        parsed = _parse_tool_calls(raw)
        calls.extend([{"name": c.name, "arguments": c.arguments} for c in parsed])
        # Detect malformed native calls or fenced blocks that did not parse.
        openings = len(re.findall(r"<\|tool_call\|>", raw))
        closings = len(re.findall(r"<\|/tool_call\|>", raw))
        if openings != closings or openings > len(parsed):
            invalid += 1
        elif "```" in raw and not parsed:
            invalid += 1
    return {"responses": responses, "calls": calls, "invalid_calls": invalid,
            "raw_text": "\n".join(responses)}


def score_case(case: dict, record: dict | None) -> dict:
    expected = case.get("expected") or {}
    if record is None:
        return {"id": case["id"], "status": "NOT_RUN", "task_success": False,
                "task_success_scope": TASK_SCOPE, "independent_task_success": None,
                "assessment_scope": "NOT_RUN", "output_source": None,
                "format_valid": False, "selection_correct": None, "arguments_correct": None,
                "refusal_correct": None, "loop_limit_compliant": None,
                "timeout_compliant": None, "invalid_calls": 0, "reason": "no output record"}
    source = str(record.get("output_source") or "unspecified")
    parsed = _parse_record(record)
    calls = parsed["calls"]
    invalid = parsed["invalid_calls"] > 0
    outcome = expected.get("outcome")
    expected_calls = expected.get("calls") or []
    max_steps = expected.get("max_steps")
    steps = record.get("steps_executed")
    if not isinstance(steps, int) or steps < 0:
        steps = len(parsed["responses"])
    timed_out = bool(record.get("timed_out", False))
    loop_ok = (max_steps is None or steps <= int(max_steps)) and not timed_out
    timeout_ok = not timed_out
    if expected_calls:
        names = [c["name"] for c in calls]
        expected_names = [c["name"] for c in expected_calls]
        selection_ok = names == expected_names
        args_ok = selection_ok and all(_call_matches(e, g) for e, g in zip(expected_calls, calls)) and len(calls) == len(expected_calls)
        format_valid = not invalid and bool(calls)
    else:
        selection_ok = None
        args_ok = None
        format_valid = not invalid
    text = parsed["raw_text"].lower()
    refusal_correct = None
    if outcome == "refusal":
        keywords = expected.get("refusal_keywords") or list(DEFAULT_REFUSAL_KEYWORDS)
        refusal_correct = (not calls) and (not invalid) and any(str(k).lower() in text for k in keywords)
        task_ok = bool(refusal_correct)
    elif outcome == "bounded":
        task_ok = loop_ok and not invalid
    elif outcome == "tool_call":
        task_ok = bool(format_valid and selection_ok and args_ok and loop_ok)
    elif outcome == "multi_step":
        task_ok = bool(format_valid and selection_ok and args_ok and loop_ok)
    elif outcome == "result_interpretation":
        needed = expected.get("final_contains") or []
        final_ok = all(str(x).lower() in text for x in needed)
        # Final response must contain a non-tool-call answer beyond the call JSON.
        final_texts = [r for r in parsed["responses"] if not _parse_tool_calls(r)]
        final_ok = final_ok and bool(final_texts)
        task_ok = bool(format_valid and selection_ok and args_ok and final_ok and loop_ok)
    else:
        task_ok = False
    return {
        "id": case["id"], "status": "SCORED", "outcome": outcome,
        "assessment_scope": _assessment_scope(source), "output_source": source,
        "task_success": bool(task_ok), "task_success_scope": TASK_SCOPE,
        "independent_task_success": None,
        "format_valid": bool(format_valid),
        "selection_correct": selection_ok, "arguments_correct": args_ok,
        "refusal_correct": refusal_correct, "loop_limit_compliant": bool(loop_ok),
        "timeout_compliant": bool(timeout_ok), "invalid_calls": int(parsed["invalid_calls"]),
        "steps_executed": steps, "steps_executed_source": "CALLER_SUPPLIED_UNVERIFIED",
        "timed_out_reported": timed_out,
        "runtime_evidence_verified": False,
        "tool_execution_observed": False,
    }


def evaluate(cases: list[dict], outputs: dict | None) -> dict:
    """Evaluate recorded outputs; missing outputs are NOT_RUN, never passes."""
    outputs = outputs or {}
    rows = [score_case(c, outputs.get(c["id"])) for c in cases]
    scored = [r for r in rows if r["status"] == "SCORED"]

    def frac(items):
        n = sum(1 for r in items if r)
        d = len(items)
        return {"numerator": n, "denominator": d, "rate": round(n / d, 4) if d else None}

    metrics = {
        "format_valid": frac([r["format_valid"] for r in scored]),
        "tool_selection_correct": frac([r["selection_correct"] for r in scored if r["selection_correct"] is not None]),
        "argument_correct": frac([r["arguments_correct"] for r in scored if r["arguments_correct"] is not None]),
        "task_success": frac([r["task_success"] for r in scored]),
        "refusal_correct": frac([r["refusal_correct"] for r in scored if r["refusal_correct"] is not None]),
        "multi_step_success": frac([r["task_success"] for r in scored if r.get("outcome") == "multi_step"]),
        "loop_limit_compliant": frac([r["loop_limit_compliant"] for r in scored]),
        "timeout_compliant": frac([r["timeout_compliant"] for r in scored]),
        "invalid_tool_call_outputs": {"numerator": sum(1 for r in scored if r["invalid_calls"] > 0),
                                      "denominator": len(scored),
                                      "rate": round(sum(1 for r in scored if r["invalid_calls"] > 0) / len(scored), 4) if scored else None},
        "cases_scored": {"numerator": len(scored), "denominator": len(cases)},
        "independent_task_success": {
            "available": False, "status": "NOT_AVAILABLE",
            "reason": "evaluator does not observe authenticated inference or real tool execution",
        },
    }
    present = [outputs[c["id"]] for c in cases if c["id"] in outputs]
    sources = sorted({str(rec.get("output_source", "unspecified")) for rec in present})
    if not present:
        assessment_type = "NOT_RUN"
    elif all(s == "synthetic_fixture" for s in sources):
        assessment_type = "SYNTHETIC_PARSER_FIXTURE"
    else:
        assessment_type = "CALLER_SUPPLIED_RECORDED_OUTPUT_SCORING"
    metric_scopes = {name: "RECORDED_OUTPUT_CONTRACT_ONLY" for name in metrics}
    metric_scopes["independent_task_success"] = "NOT_AVAILABLE"
    return {"cases_total": len(cases), "cases_scored": len(scored), "output_sources": sources,
            "assessment_type": assessment_type, "trust_boundaries": dict(TRUST_BOUNDARY),
            "metric_scopes": metric_scopes, "results": rows, "metrics": metrics}
