"""Pure-stdlib validation of the balanced SFT preparation artifacts (no torch)."""
import hashlib
import json
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/sft/balanced_v1"
HIST = ROOT / "data/sft/tool_use.jsonl"


class BalancedSftTests(unittest.TestCase):
    def test_manifest_hashes_splits_and_preserved_seed(self):
        manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema"], "balanced-sft-manifest/v1")
        self.assertEqual(set(manifest["files"]), {"train.jsonl", "dev.jsonl"})
        for name, meta in manifest["files"].items():
            p = OUT / name
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), meta["sha256"])
            self.assertGreater(len(p.read_text(encoding="utf-8").splitlines()), 0)
        self.assertEqual(manifest["historical_seed_sha256"], hashlib.sha256(HIST.read_bytes()).hexdigest())
        self.assertEqual(manifest["overlap_count"], 0)
        self.assertTrue(manifest["evaluation_prompt_overlap_checked"])
        self.assertEqual(manifest["records_total"], 158)
        self.assertIn("158 records", manifest["note"])
        self.assertNotIn("156 records", manifest["note"])
        self.assertEqual(len(HIST.read_text(encoding="utf-8").splitlines()), 174)
        actual_total = 0
        for name in ("train.jsonl", "dev.jsonl"):
            rows = [json.loads(l) for l in (OUT / name).read_text(encoding="utf-8").splitlines() if l.strip()]
            meta = manifest["files"][name]
            actual_total += len(rows)
            self.assertEqual(meta["records"], len(rows))
            tool_counts, category_counts = Counter(), Counter()
            for r in rows:
                for m in r["messages"]:
                    if m.get("role") == "assistant" and m.get("content", "").startswith("<|tool_call|>"):
                        call = json.loads(m["content"].split("<|tool_call|>", 1)[1].split("<|/tool_call|>", 1)[0])
                        tool_counts[call["name"]] += 1
                cats = set()
                if any(m.get("role") == "tool" and "approval denied" in m.get("content", "").lower() for m in r["messages"]):
                    cats.add("refusal")
                elif any(m.get("role") == "tool" and "not found" in m.get("content", "").lower() for m in r["messages"]):
                    cats.add("error_correction")
                elif sum(1 for m in r["messages"] if m.get("role") == "tool") > 1:
                    cats.add("multi_step")
                elif any(m.get("role") == "assistant" and "cannot execute" in m.get("content", "").lower() for m in r["messages"]):
                    cats.add("invalid_request")
                else:
                    cats.add("single_tool")
                category_counts.update(cats)
            self.assertEqual(meta["tool_calls"], dict(sorted(tool_counts.items())))
            self.assertEqual(meta["categories"], dict(sorted(category_counts.items())))
        self.assertEqual(actual_total, 158)

    def test_splits_disjoint_from_eval_and_historical_and_tools_balanced(self):
        def norm(s):
            return " ".join(str(s).lower().split())

        all_prompts = {}
        for split in ("train", "dev"):
            rows = [json.loads(l) for l in (OUT / f"{split}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertGreater(len(rows), 0)
            prompts = []
            for r in rows:
                self.assertEqual(r["messages"][1]["role"], "user")
                prompts.append(norm(r["messages"][1]["content"]))
                for m in r["messages"]:
                    if m.get("role") == "assistant" and "<|tool_call|>" in m.get("content", ""):
                        self.assertIn("<|/tool_call|>", m["content"])
            self.assertEqual(len(prompts), len(set(prompts)))
            for p in prompts:
                self.assertNotIn(p, all_prompts)
                all_prompts[p] = split
        hist_prompts = set()
        for line in HIST.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                hist_prompts |= {norm(m.get("content", "")) for m in rec.get("messages", []) if m.get("role") == "user"}
        eval_prompts = set()
        for p in (ROOT / "data/eval").glob("tool_use_v1_*.jsonl"):
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    eval_prompts.add(norm(json.loads(line)["prompt"]))
        self.assertFalse(set(all_prompts) & hist_prompts)
        self.assertFalse(set(all_prompts) & eval_prompts)
        manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
        for split in ("train", "dev"):
            calls = manifest["files"][f"{split}.jsonl"]["tool_calls"]
            for tool in ("calculator", "list_dir", "read_file", "write_file", "search_files", "now", "http_get"):
                self.assertGreater(calls.get(tool, 0), 0, (split, tool))
            self.assertLess(calls["calculator"], max(calls.values()))
            for cat in ("single_tool", "multi_step", "refusal", "error_correction", "invalid_request"):
                self.assertGreater(manifest["files"][f"{split}.jsonl"]["categories"].get(cat, 0), 0, (split, cat))


if __name__ == "__main__":
    unittest.main()
