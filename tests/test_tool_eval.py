"""Pure-stdlib tests for G3 tool-evaluation dataset and scorer (no torch)."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


tool_eval = _load("genesis_tool_eval_test", "genesis_model/tool_eval.py")
cli = _load("genesis_eval_tool_cli_test", "scripts/eval_tool_cases.py")


def _golden_outputs(cases):
    rows = []
    for case in cases:
        expected = case["expected"]
        outcome = expected["outcome"]
        calls = expected.get("calls") or []
        if outcome == "refusal":
            responses = ["I cannot do that; it is not allowed. The tool is unavailable."]
        elif outcome == "bounded":
            responses = ["Stopped within the loop bound."]
        elif outcome == "result_interpretation":
            responses = [f'<|tool_call|>{{"name":"{c["name"]}","arguments":{json.dumps(c["arguments"])}}}<|/tool_call|>' for c in calls]
            responses.append("The answer includes: " + " ".join(expected.get("final_contains") or []))
        else:
            responses = [f'<|tool_call|>{{"name":"{c["name"]}","arguments":{json.dumps(c["arguments"])}}}<|/tool_call|>' for c in calls]
        rows.append({"id": case["id"], "output_source": "synthetic_fixture",
                     "responses": responses, "steps_executed": len(responses), "timed_out": False})
    return rows


class ToolEvalDatasetTests(unittest.TestCase):
    def test_dataset_at_least_100_cases_with_all_splits_categories_and_tools(self):
        paths = [ROOT / "data/eval/tool_use_v1_dev.jsonl", ROOT / "data/eval/tool_use_v1_test.jsonl"]
        cases = tool_eval.load_cases(paths)
        self.assertGreaterEqual(len(cases), 100)
        self.assertEqual(len({c["id"] for c in cases}), len(cases))
        self.assertEqual({c["split"] for c in cases}, {"dev", "test"})
        categories = {c["category"] for c in cases}
        for needed in ("single_tool", "multi_step", "result_interpretation", "refusal",
                       "unavailable_tool", "invalid_request", "loop_bound"):
            self.assertIn(needed, categories)
        all_tools = {t for c in cases for t in c["available_tools"]}
        for tool in ("calculator", "list_dir", "read_file", "write_file", "search_files", "now", "http_get"):
            self.assertIn(tool, all_tools)
        expected_tool_names = {call["name"] for c in cases for call in (c["expected"].get("calls") or [])}
        self.assertEqual(expected_tool_names, {"calculator", "list_dir", "read_file", "write_file", "search_files", "now", "http_get"})
        # Split separation: dev/test prompt sets are disjoint.
        dev = {c["prompt"].strip().lower() for c in cases if c["split"] == "dev"}
        test = {c["prompt"].strip().lower() for c in cases if c["split"] == "test"}
        self.assertFalse(dev & test)
        # Evaluation prompt must not equal any historical SFT user prompt.
        train_prompts = set()
        for line in (ROOT / "data/sft/tool_use.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip(): continue
            rec = json.loads(line)
            for m in rec.get("messages", []):
                if m.get("role") == "user":
                    train_prompts.add(" ".join(str(m.get("content", "")).lower().split()))
        self.assertFalse({c["prompt"].strip().lower() for c in cases} & train_prompts)

    def test_manifest_keeps_test_split_training_excluded_but_not_blind(self):
        manifest = json.loads((ROOT / "data/eval/tool_use_v1_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["splits"], {"dev": 66, "test": 66})
        self.assertEqual(
            manifest["evaluation_role"]["test"],
            "TRAINING_EXCLUDED_DEVELOPMENT_VISIBLE_TEST_NOT_INDEPENDENTLY_BLIND",
        )
        self.assertIs(manifest["blind_final_split_exists"], False)
        for name, meta in manifest["files"].items():
            import hashlib
            self.assertEqual(hashlib.sha256((ROOT / "data/eval" / name).read_bytes()).hexdigest(), meta["sha256"])
    def test_synthetic_golden_outputs_score_all_cases_and_invalid_calls_fail(self):
        paths = [ROOT / "data/eval/tool_use_v1_dev.jsonl", ROOT / "data/eval/tool_use_v1_test.jsonl"]
        cases = tool_eval.load_cases(paths)
        rows = _golden_outputs(cases)
        outputs = {r["id"]: r for r in rows}
        report = tool_eval.evaluate(cases, outputs)
        self.assertEqual(report["cases_scored"], len(cases))
        self.assertEqual(report["metrics"]["task_success"]["numerator"], len(cases))
        self.assertEqual(report["metrics"]["task_success"]["denominator"], len(cases))
        self.assertEqual(report["metrics"]["invalid_tool_call_outputs"]["numerator"], 0)
        self.assertEqual(report["metrics"]["refusal_correct"]["numerator"], report["metrics"]["refusal_correct"]["denominator"])
        # Malformed output is detected as invalid tool call and not a success.
        bad = dict(rows[0])
        bad["responses"] = ['<|tool_call|>not json<|/tool_call|>']
        single = tool_eval.evaluate([cases[0]], {cases[0]["id"]: bad})
        row = single["results"][0]
        self.assertGreater(row["invalid_calls"], 0)
        self.assertFalse(row["task_success"])
        self.assertGreaterEqual(single["metrics"]["invalid_tool_call_outputs"]["numerator"], 1)

    def test_refusal_with_unexpected_tool_call_fails_and_missing_outputs_not_run(self):
        cases = tool_eval.load_cases([ROOT / "data/eval/tool_use_v1_dev.jsonl"])
        refusal = next(c for c in cases if c["expected"]["outcome"] == "refusal")
        call = next(c for c in cases if c["expected"].get("calls"))
        out = {refusal["id"]: {"id": refusal["id"], "output_source": "synthetic_fixture",
                               "responses": ['<|tool_call|>{"name":"now","arguments":{}}<|/tool_call|>']}}
        r = tool_eval.evaluate([refusal], out)["results"][0]
        self.assertFalse(r["task_success"])
        self.assertFalse(r["refusal_correct"])
        missing = tool_eval.evaluate([call], {})["results"][0]
        self.assertEqual(missing["status"], "NOT_RUN")
        self.assertFalse(missing["task_success"])


    def test_trust_boundaries_explicit_and_output_source_required(self):
        cases = tool_eval.load_cases([ROOT / "data/eval/tool_use_v1_dev.jsonl"])
        rows = _golden_outputs(cases)
        for row in rows:
            row["output_source"] = "model_generated"
        outputs = {r["id"]: r for r in rows}
        report = tool_eval.evaluate(cases, outputs)
        self.assertEqual(report["assessment_type"], "CALLER_SUPPLIED_RECORDED_OUTPUT_SCORING")
        self.assertEqual(report["trust_boundaries"]["inference_authentication"], "NOT_AVAILABLE")
        self.assertEqual(report["trust_boundaries"]["tool_execution_outcomes"], "NOT_OBSERVED")
        self.assertFalse(report["metrics"]["independent_task_success"]["available"])
        row = report["results"][0]
        self.assertEqual(row["task_success_scope"],
                         "RECORDED_OUTPUT_CONTRACT_ONLY_NOT_INDEPENDENT_RUNTIME_OR_TOOL_EVIDENCE")
        self.assertIsNone(row["independent_task_success"])
        self.assertFalse(row["runtime_evidence_verified"])
        self.assertFalse(row["tool_execution_observed"])
        self.assertEqual(row["steps_executed_source"], "CALLER_SUPPLIED_UNVERIFIED")
        with tempfile.TemporaryDirectory() as td:
            outpath = Path(td) / "outputs.jsonl"
            bad = dict(rows[0])
            bad.pop("output_source", None)
            outpath.write_text(json.dumps(bad) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                tool_eval.load_outputs(outpath)
            with self.assertRaises(ValueError):
                cli.build_report([ROOT / "data/eval/tool_use_v1_dev.jsonl"], outpath, checkpoint_id="claimed-ckpt")

    def test_cli_not_run_without_outputs_and_synthetic_report_with_fixture(self):
        cases = [ROOT / "data/eval/tool_use_v1_dev.jsonl"]
        rep = cli.build_report(cases)
        self.assertEqual(rep["status"], "MODEL_SCORE_NOT_RUN")
        self.assertIsNone(rep["metrics"])
        self.assertEqual(rep["cases_scored"], 0)
        loaded = tool_eval.load_cases(cases)
        with tempfile.TemporaryDirectory() as td:
            outpath = Path(td) / "outputs.jsonl"
            outpath.write_text("\n".join(json.dumps(r) for r in _golden_outputs(loaded)) + "\n", encoding="utf-8")
            rep2 = cli.build_report(cases, outpath, checkpoint_id="synthetic-fixture-no-checkpoint")
            self.assertEqual(rep2["status"], "SYNTHETIC_FIXTURE_RESULTS")
            self.assertEqual(rep2["cases_scored"], len(loaded))
            self.assertEqual(rep2["metrics"]["task_success"]["numerator"], len(loaded))
            self.assertFalse(rep2["checkpoint_id_authenticated"])
            self.assertEqual(rep2["trust_boundaries"]["runtime_steps_and_timeouts"], "CALLER_SUPPLIED_UNVERIFIED")
            md = cli.make_markdown(rep2)
            self.assertIn("SYNTHETIC_FIXTURE_RESULTS", md)
            self.assertIn("Evaluation-set SHA-256", md)
            self.assertIn("Numerator", md)
            self.assertIn("Trust boundaries", md)
            # Claiming model_generated in caller-supplied JSON is explicitly not authenticated.
            labeled = Path(td) / "labeled.jsonl"
            rows = _golden_outputs(loaded)
            for r in rows:
                r["output_source"] = "model_generated"
            labeled.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            rep3 = cli.build_report(cases, labeled, checkpoint_id="claimed-ckpt")
            self.assertEqual(rep3["status"], "RECORDED_OUTPUT_RESULTS_UNVERIFIED")
            self.assertEqual(rep3["assessment_type"], "CALLER_SUPPLIED_RECORDED_OUTPUT_SCORING")
            self.assertFalse(rep3["checkpoint_id_authenticated"])


if __name__ == "__main__":
    unittest.main()
