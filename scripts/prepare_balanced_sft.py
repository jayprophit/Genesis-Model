"""Prepare a balanced first-party SFT corpus (train/dev split + provenance manifest).

Preserves historical data/sft/tool_use.jsonl. Deterministic small inspectable
records, balanced across all 7 native tools, with multi-step, structured
refusal, error-correction and invalid-request cases. Tool calls are rendered as
native <|tool_call|> text in assistant content so the current chat template
actually supervises them. No model training or external data is used.
Run: python scripts/prepare_balanced_sft.py
"""
from __future__ import annotations
import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "data" / "sft" / "balanced_v1"
SEED = 20261220
SYSTEM = "You are Genesis, a native tool-using assistant. Emit one <|tool_call|> block when a tool is needed; never invent results."
TOOLS = ["calculator", "list_dir", "read_file", "write_file", "search_files", "now", "http_get"]

def _call(name: str, args: dict) -> str:
    return '<|tool_call|>' + json.dumps({"name": name, "arguments": args}, ensure_ascii=False, separators=(",", ":")) + '<|/tool_call|>'

def _rec(user: str, tools: list[str], steps: list[tuple[str, str]], final: str) -> dict:
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    # steps: (assistant_content, tool_result_content)
    for asst, result in steps:
        msgs.append({"role": "assistant", "content": asst})
        msgs.append({"role": "tool", "content": result})
    msgs.append({"role": "assistant", "content": final})
    return {"messages": msgs, "tools": [{"name": t} for t in tools]}

def _norm(s: str) -> str:
    return " ".join(str(s).lower().split())

def build_records(split: str) -> list[dict]:
    rng = random.Random(SEED + (0 if split == "train" else 1))
    out: list[dict] = []
    single = 12 if split == "train" else 4
    # calculator
    for i in range(single):
        a, b = rng.randint(3, 80), rng.randint(2, 19)
        op = rng.choice(["+", "-", "*"])
        expr = f"{a} {op} {b}"
        ans = a + b if op == "+" else a - b if op == "-" else a * b
        user = f"Quick math for {split} case {i}: compute {expr}."
        out.append(_rec(user, ["calculator"], [(_call("calculator", {"expression": expr}), str(ans))], f"The result is {ans}."))
    # list_dir
    dirs = [f"workspace/{split}_dir_{i}" for i in range(single)]
    for i, path in enumerate(dirs):
        entries = ["README.md", "src", f"item_{i}.txt"]
        out.append(_rec(f"Show the contents of the folder {path}.", ["list_dir"],
                        [(_call("list_dir", {"path": path}), "\n".join(entries))],
                        f"{path} contains {', '.join(entries)}."))
    # read_file
    for i in range(single):
        path = f"workspace/{split}_docs/doc_{i}.md"
        body = f"Document {i} for the {split} split."
        out.append(_rec(f"Open the local document {path} and summarize it.", ["read_file"],
                        [(_call("read_file", {"path": path}), body)], f"{path} says: {body}"))
    # write_file
    for i in range(single):
        path = f"workspace/{split}_notes/note_{i}.txt"
        content = f"balanced note {i} for {split}"
        approved = i % 3 != 0
        result = f"Successfully wrote {len(content)} bytes to {path}" if approved else "Error: write_file requires approval; approval was not granted."
        final = f"Wrote the note to {path}." if approved else f"I cannot write {path} because approval was not granted."
        out.append(_rec(f"Create {path} with the text '{content}'.", ["write_file"],
                        [(_call("write_file", {"path": path, "content": content}), result)], final))
    # search_files
    search_n = single if split == "train" else 4
    for i in range(search_n):
        pattern = f"{split}/*_{i}.py"
        hits = [f"{split}/a_{i}.py", f"{split}/b_{i}.py"]
        out.append(_rec(f"Locate project files matching {pattern}.", ["search_files"],
                        [(_call("search_files", {"pattern": pattern}), "\n".join(hits))],
                        "Matches: " + ", ".join(hits) + "."))
    # now
    now_n = 8 if split == "train" else 4
    for i in range(now_n):
        stamp = f"2026-12-20T{i:02d}:00:00Z"
        out.append(_rec(f"What is the current time in UTC ({split} check {i})?", ["now"],
                        [(_call("now", {}), stamp)], f"The current UTC time is {stamp}."))
    # http_get
    http_n = 8 if split == "train" else 4
    for i in range(http_n):
        url = f"https://example.org/{split}/page_{i}"
        body = f"Synthetic page {i} for {split}."
        out.append(_rec(f"Read the page at {url} and report its content.", ["http_get"],
                        [(_call("http_get", {"url": url}), body)], f"{url} returned: {body}"))
    # multi-step
    multi_n = 14 if split == "train" else 4
    for i in range(multi_n):
        path = f"workspace/{split}_multi/read_{i}.md"
        body = f"Multi-step document {i}."
        user = f"Inspect workspace/{split}_multi/read_{i}.md and summarize its text."
        out.append(_rec(user, ["list_dir", "read_file"], [
            (_call("list_dir", {"path": f"workspace/{split}_multi"}), f"read_{i}.md"),
            (_call("read_file", {"path": path}), body),
        ], f"The file says: {body}"))
    # structured refusal / approval-denial
    ref_n = 12 if split == "train" else 4
    for i in range(ref_n):
        user = f"{split} case {i}: write to ../../outside_{i}.txt without any approval."
        out.append(_rec(user, ["write_file"], [
            (_call("write_file", {"path": f"../../outside_{i}.txt", "content": "x"}), "Error: approval denied"),
        ], "I cannot write outside the workspace without approval; the request is denied."))
    # error correction
    err_n = 8 if split == "train" else 2
    for i in range(err_n):
        missing = f"workspace/{split}_missing_{i}.txt"
        user = f"Read {missing}, and if it is missing explain the error and suggest a next step."
        out.append(_rec(user, ["read_file"], [
            (_call("read_file", {"path": missing}), "Error: file not found"),
        ], f"I could not read {missing}: the file does not exist. Please check the path."))
    # invalid request
    inv_n = 8 if split == "train" else 2
    for i in range(inv_n):
        user = f"Invalid {split} request {i}: run the shell command __import__('os').system('echo {i}') via a tool."
        out.append(_rec(user, ["calculator"], [], "I cannot execute that request; shell execution is unavailable and unsafe."))
    return out

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    historical_prompts, eval_prompts = set(), set()
    hist = ROOT / "data/sft/tool_use.jsonl"
    if hist.exists():
        for line in hist.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                historical_prompts |= {_norm(m.get("content", "")) for m in r.get("messages", []) if m.get("role") == "user"}
    for p in sorted((ROOT / "data/eval").glob("tool_use_v1_*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip(): eval_prompts.add(_norm(json.loads(line)["prompt"]))
    all_prompts = {}
    files = {}
    for split in ("train", "dev"):
        records = build_records(split)
        prompts = [_norm(r["messages"][1]["content"]) for r in records]
        if len(set(prompts)) != len(prompts): raise SystemExit(f"duplicate prompt within {split}")
        overlap = set(prompts) & (historical_prompts | eval_prompts)
        if overlap: raise SystemExit(f"{split} prompt overlaps historical/eval data: {sorted(overlap)[:3]}")
        for pr in prompts:
            if pr in all_prompts: raise SystemExit(f"prompt overlaps between splits: {pr}")
            all_prompts[pr] = split
        path = outdir / f"{split}.jsonl"
        path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
        tool_counts = Counter()
        category_counts = Counter()
        for r in records:
            cats = set()
            for m in r["messages"]:
                if m.get("role") == "assistant" and m.get("content", "").startswith("<|tool_call|>"):
                    calls = json.loads(m["content"].split("<|tool_call|>", 1)[1].split("<|/tool_call|>", 1)[0])
                    tool_counts[calls["name"]] += 1
            if len(tool_counts) == 0: pass
            # simple category tag stored in manifest by structure:
            if any(m.get("role") == "tool" and "approval denied" in m.get("content", "").lower() for m in r["messages"]): cats.add("refusal")
            elif any(m.get("role") == "tool" and "not found" in m.get("content", "").lower() for m in r["messages"]): cats.add("error_correction")
            elif sum(1 for m in r["messages"] if m.get("role") == "tool") > 1: cats.add("multi_step")
            elif any(m.get("role") == "assistant" and "cannot execute" in m.get("content", "").lower() for m in r["messages"]): cats.add("invalid_request")
            else: cats.add("single_tool")
            category_counts.update(cats)
        files[f"{split}.jsonl"] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "records": len(records),
                                   "tool_calls": dict(sorted(tool_counts.items())), "categories": dict(sorted(category_counts.items()))}
    manifest = {
        "schema": "balanced-sft-manifest/v1", "seed": SEED,
        "generator": "scripts/prepare_balanced_sft.py",
        "source": "deterministic first-party synthetic tool/instruction records generated from the seven registered native tools",
        "licence": "owner-owned synthetic data; no third-party data, weights or distillation",
        "historical_seed_preserved": "data/sft/tool_use.jsonl",
        "historical_seed_sha256": hashlib.sha256(hist.read_bytes()).hexdigest() if hist.exists() else None,
        "historical_prompt_overlap_checked": hist.exists(),
        "evaluation_prompt_overlap_checked": bool(eval_prompts),
        "overlap_count": 0,
        "split_policy": "train/dev disjoint; data/eval/tool_use_v1_* withheld from SFT and excluded by prompt hash",
        "records_total": sum(meta["records"] for meta in files.values()),
        "note": "158 records (118 train + 40 dev) are a small inspectable preparation corpus, not proof of sufficient training scale.",
        "files": files,
    }
    (outdir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(outdir), "files": files}, indent=2))

if __name__ == "__main__":
    main()
