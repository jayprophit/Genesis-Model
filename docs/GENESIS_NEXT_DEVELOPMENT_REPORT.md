# Genesis — G0/G1 baseline audit and next development report

**Status: bounded G0 audit completed; safe G1 reporting correction implemented and
tested; model training, checkpoint access, external execution and release are
NOT performed. Independent review NOT DONE.** All capabilities below retain the
labels `PROPOSED / IMPLEMENTED / TESTED / EXPERIMENTALLY VERIFIED /
INDEPENDENTLY VERIFIED / BLOCKED / RELEASED`; historical reports are not
rewritten.

## 1. Exact repository identities, branches, commits and hashes

Verified remotely on 2026-12-20:

| Repository | Branch | Head commit | Tree | Status |
|---|---|---|---|---|
| `jayprophit/Genesis` | `main` | `f8484cb9afcedded805eca3d7d12c03352b1a21c` | `ab4b94b5fbc22e72e6d32834213ebadbc05228bc` | unchanged |
| `jayprophit/Genesis-Model` | `main` | `f8484cb9afcedded805eca3d7d12c03352b1a21c` | `ab4b94b5fbc22e72e6d32834213ebadbc05228bc` | source snapshot inspected |
| `jayprophit/Genesis-Model` | `research/genesis-next-development` | created from `f8484cb9afcedded805eca3d7d12c03352b1a21c` | — | isolated work branch |

Both repositories currently point at the **same commit and tree**, not merely
the same README. The inspected tree is 660 KB and contains the Genesis Model /
Agent Python implementation, tests, configs, docs and two small data files.
No C++ organism source is present in either current `main` tree.

Key SHA-256 values at `f8484cb9`:

| File | SHA-256 |
|---|---|
| `README.md` | `ec4224613be4ea486934ebe256845707105d19c88103bb18169dcbec98ab9e5e` |
| `docs/GENESIS_STATUS.yaml` | `a53917307b80d96d1973b71be325a207f1b7dd43c9c4e8feea29781a15d90017` |
| `docs/GENESIS_DEVELOPMENT_INVENTORY.md` | `8a8bf1d5d3b7487d08b83a677273288a9ddfc0166bf55fddb76f7f065935d3f8` |
| `docs/COMPONENT_CHECKLIST.md` | `454dea0ae005b09ac15ff8c3df3661a8b4ac51c2800f771cc669f97e39b037a4` |
| `docs/EVIDENCE.md` | `9686491450d3f33109b9c457a6f37f9eb63046c0ba7b7aa3645fa929555878ed` |
| `docs/GAP_ANALYSIS.md` | `1f0b60ba098a298673e94afaf743177a8b0bde7e8dad2dd521039a946c0585ab` |
| `reports/WEEK1_CRITICAL_PATH_RESULTS_2026-10-25.md` | `a2c3390d311925567caab53c3b630217f16dc85179353e16045fa54b160b769e` |
| `reports/SFT_STAGE_SCOPE_2026-10-25.md` | `bc2ba7ce96ad0ec22e66b7348d60f4283cb26a09f716a67b57778f7184126306` |
| `reports/eval_heldout_local_1m_gutenberg_2026-10-25.json` | `94a3458e3d6086e063279329b24763d5b20b68a3b048aeaf7fd59c528e2fe8ed` |
| `data/sft/tool_use.jsonl` | `fbd5497471564b28eee2d59994578ec7717ffe6f5aa7dfd5d1db4351794e4330` |

## 2. Reconciled architecture and ownership map (provisional)

Current evidence on both repositories is the **model layer + native Python
agent prototype**, not two separate implementations:

- `Genesis Model` (`genesis_model/model.py`, `tokenizer.py`, `train.py`,
  `checkpoint.py`, `eval.py`, `server.py`, scripts) — first-party tokenizer,
  transformer/vision prototype, training/checkpoint/evaluation and minimal HTTP.
- `Genesis Agent` (`genesis_model/agent.py`, `tools.py`) — bounded native loop
  and tool protocol in this same tree.
- `Genesis Organism` (identity/memory/authority/C++ runtime) — **not present in
  either inspected tree**; referenced as external/unconfirmed in docs.
- `Agent-Bridge` boundary — `genesis_model/aetherius_bridge.py` is experimental:
  it hardcodes `C:/Users/jpowe/Desktop/Projects/Agent-Bridge` into `sys.path`,
  routes model inference to an external Ollama/Qwen backend (`qwen3.5:0.8b`),
  and passes `owner_authorized=True` from the adapter context. It is **not**
  production-safe authorization proof and must stay isolated from Release A.
- `Aetherius ONE` — unintegrated for this model; Release B uses an approved
  existing provider while Genesis develops separately.

**Provisional development choice:** `jayprophit/Genesis-Model` on
`research/genesis-next-development` is used for this G0/G1 model/evaluation
report and correction. `jayprophit/Genesis` is left untouched. Owner must
confirm whether `Genesis` is the future C++ organism repository or whether the
two histories should be separated/consolidated by a later approved migration.

Documentation contradictions recorded (not silently rewritten):
- `docs/GENESIS_DEVELOPMENT_INVENTORY.md` describes a local Windows tree with
  545 files, 9 modified/14 untracked files, `.git` internals, local corpora,
  runs and files not present at the published commit; it is historical local
  observation, not current repository inventory.
- `docs/GAP_ANALYSIS.md` says "No cloud model used"/local-only while
  `aetherius_bridge.py` explicitly references Ollama Qwen; that adapter is an
  experimental integration assumption, not independently trained Genesis core.
- `README.md` roadmap/checklist status labels mix implemented components with
  release-level claims; release acceptance remains governed by the DoD matrix
  below, not component presence.

## 3. Current implemented component inventory

| Component | Evidence in tree | Classification / limitation |
|---|---|---|
| Byte-level BPE tokenizer | `genesis_model/tokenizer.py`, `tests/test_tokenizer.py` | IMPLEMENTED; tests exist but not rerun locally (torch/pytest absent) |
| Transformer decoder (RMSNorm/RoPE/GQA/SwiGLU/tied embeddings), KV cache | `genesis_model/model.py`, `tests/test_model.py` | IMPLEMENTED + local historical tests; no fresh model run here |
| Vision tower | `model.py`, synthetic gradient/shape tests | IMPLEMENTED; synthetic only, not real-world vision |
| Tool protocol/registry | `genesis_model/tools.py`, `tests/test_tools.py` | IMPLEMENTED; schema/approval/path checks; native tool-call competence NOT demonstrated |
| Agent loop | `genesis_model/agent.py`, `tests/test_agent.py` | IMPLEMENTED with scripted backend tests; real-model 3-task cycle BLOCKED/not met |
| Data/training/checkpoint/resume | `data.py`, `train.py`, `checkpoint.py`, `scripts/local_train.py`, tests | IMPLEMENTED and historically tested on Windows/GTX 1050 Ti; checkpoint/local data NOT in repo |
| Evaluation | `eval.py`, `scripts/eval_heldout.py`, `scripts/validate_sft.py` | PARTIAL; historical held-out evaluation exists; aggregation bug fixed in this branch; missing broad held-out tool evaluation |
| Local HTTP runtime | `genesis_model/server.py` | PARTIAL (minimal research server; no auth/streaming/cancellation/session persistence/CORS restriction) |
| Experimental Agent-Bridge adapter | `genesis_model/aetherius_bridge.py` | EXPERIMENTAL / NOT production-safe; hardcoded Windows path, Ollama/Qwen, adapter `owner_authorized=True` |
| SFT tool corpus | `data/sft/tool_use.jsonl` | PRESENT; 174 records, but heavily calculator-weighted and without separate held-out split; not proven to have trained a released checkpoint |
| C++ organism / native runtime / speech / real multimodal | absent in inspected tree | SPEC / NOT PRESENT |

## 4. Experimental checkpoint inventory and availability

Expected local artifacts named in historical records:
- `runs/local_1m_clean/genesis.pt` — historical clean `local_1m` checkpoint (1,217,664 params, 2,441 steps, 19,996,672 tokens, text_ce 3.4716, held-out clean bpb 1.638118 per `docs/heldout_local_1m_clean.json`).
- `runs/local_1m_gutenberg/genesis.pt` — earlier 13-book-shard checkpoint (1,217,664 params, 1,220 steps, 9,994,240 tokens, text_ce 3.5639; later Week 1 baseline).
- `runs/local_1m_gutenberg/local_plan.json` — training plan needed for contamination overlap check.
- `data/local/gutenberg/` and `data/local/gutenberg_heldout/` — local corpora/heldout source files.

**Availability result: CHECKPOINT NOT ACCESSIBLE.** None of `runs/**`, local
corpora, `*.pt`, `*.ckpt` or `*.bin` exist in the published commit/tarball;
`.gitignore` excludes `data/local/` and `runs/`. Historical metrics are retained
as historical records only and were not freshly validated here. Do not conflate
the clean checkpoint's full 885,447-token held-out evaluation with the later
Week 1 gutenberg checkpoint's 64-block-per-file evaluation (different
checkpoint/training-plan baseline).

## 5. Verified dataset and evaluation provenance

- Training corpus is public-domain Gutenberg per historical docs, with manifest
  claims in `docs/DATASET_REGISTRY.md`/`EVIDENCE.md`; local corpus and per-file
  manifests are **not in the repository**. Clean run historical claim: 57
  training files, 19,996,672 tokens, corpus_sha256
  `9ea3c5dcb1461863f2f11ae5fce304ddc8f6683846fa9667de594c2761adedf0`.
  Earlier gutenberg run historical claim: 13-book shard, corpus_sha256
  `76cb6d12ed0b9e267a72ec442de779b02a8786e8737eac19621900d5a8b40fe8`.
- `docs/heldout_local_1m_clean.json`: historical clean full-file held-out eval
  on `pg1342`+`pg1399`, 885,447 scored tokens, loss 3.467427, ppl 32.0542,
  bpb 1.638118, overlap `[]` against 57 training files. **Historical only;
  checkpoint/corpus not available here.**
- `reports/eval_heldout_local_1m_gutenberg_2026-10-25.json`: historical Week 1
  eval on disjoint books `pg34566`, `pg5`, `pg753`, 64 blocks × 256 tokens per
  file; per-file loss 4.405/4.887/5.567, bpB 2.119/2.496/2.870. Finding: its
  `combined` block was computed by a capped combined pass and matches only the
  first file (`pg34566`: scored_tokens 16384, bytes 49133), so it is **not** a
  true all-file combined metric. This branch corrects future aggregation; the
  historical JSON/file is preserved untouched.
- Tool/instruction corpus `data/sft/tool_use.jsonl`: 174 JSONL records, 134
  unique user prompts, 10 records with multiple tool calls. Tool call counts:
  calculator 70, write_file 35, read_file 30, list_dir 19, http_get 15,
  search_files 5, now 5. The deterministic generator templates are heavily
  calculator/arithmetic-biased and use Windows-style paths; no separate
  train/dev/held-out SFT split manifest and no contamination proof for these
  templates are present. The historical SFT scope report says "5 examples"; the
  committed corpus is now 174 records (documents are out of sync).
- `data/corpus/genesis_seed.txt` is a small seed corpus; it is not a training
  result. `docs/heldout_local_1m_clean.json` and the report JSON are the only
  published evaluation records in the tree.

## 6. Existing versus new test results

- Environment here: Python interpreter available, but **torch and pytest are
  not installed** (`ModuleNotFoundError` for both). Therefore the 32-test
  historical suite (`docs/EVIDENCE.md`) could not be rerun locally; this is
  recorded as **NOT RUN**, not passed.
- New pure-stdlib regression test `tests/test_eval_metrics.py`: **2 tests PASS**
  locally via `python3 -m unittest tests.test_eval_metrics -q` (no torch import;
  loads helper by path).
- `py_compile` passed for `genesis_model/eval_metrics.py`,
  `scripts/eval_heldout.py`, and `tests/test_eval_metrics.py`.
- No model checkpoint or torch runtime is available, so fresh model
  training/evaluation/tool-format measurements are **BLOCKED**; no benchmark
  value was fabricated.

## 7. Confirmed model-learning limitations

1. Historical `local_1m` is a ~1.2M-parameter plain Gutenberg continuation
   prototype; training loss 3.4716 is not evidence of instruction following or
   reasoning.
2. Week 1 historical tool-format evaluation on `local_1m_gutenberg`: **0/4 valid
   tool calls, tool_accuracy 0.0**; outputs were Gutenberg-style prose. Root
   cause confirmed as absent instruction/tool SFT (and training context).
3. Native agent 3-task cycle: **BLOCKED** historically by a 1,074-token agent
   prompt vs 256-token trained context (`ValueError: sequence 1084 exceeds
   max_seq_len 256`); reducing prompt alone does not supply tool competence.
4. No evidence yet that the existing 174-record SFT file was trained into a
   validated checkpoint, nor a published held-out tool evaluation result for a
   trained candidate.
5. Vision is synthetic-only; speech/multimodal/native C++ runtime are not
   implemented. Current repository does not contain a production checkpoint.
6. Checkpoint/held-out files are not in GitHub; fresh reproduction requires
   owner-local data/checkpoints or authorized recompute.

## 8. Code corrections implemented in this branch

Narrow G1 evaluation-reporting correction only; no training or experimental
result was rewritten:

- Added `genesis_model/eval_metrics.py` with pure-stdlib
  `combine_per_file_metrics(per_file)`, aggregating tokens, blocks,
  scored_tokens, scored bytes, weighted loss/perplexity and bits-per-byte by
  scored-token weight; handles empty/None rows.
- Updated `scripts/eval_heldout.py` so the `combined` row is the weighted
  aggregation of every held-out file's scored blocks instead of a second capped
  pass that could score only the first file when `--max-blocks` is set. Added
  a report note explaining the aggregation.
- Added `tests/test_eval_metrics.py` (2 tests) proving all-file weighting and
  empty/unscored handling; historical report/checkpoint metrics preserved.
- No changes to model weights, training pipeline, external repositories, C++
  organism, Release A, or live providers.

## 9. Tool-use and native-agent evaluation results

| Measurement | Checkpoint/dataset | Result | Classification |
|---|---|---|---|
| Held-out text bpb (clean) | `local_1m_clean`, pg1342+pg1399 full held-out (historical) | 1.638118 bpb, ppl 32.0542 (885,447 scored tokens) | HISTORICALLY EXPERIMENTALLY VERIFIED; checkpoint inaccessible here |
| Held-out text bpB (Week 1) | `local_1m_gutenberg`, disjoint pg34566/pg5/pg753, 64 blocks each (historical) | 2.119/2.496/2.870; combined JSON first-file-only bug fixed for future runs | HISTORICAL; combined row previously misleading |
| Tool-format validity | `local_1m_gutenberg`, 4 bare-prompt cases | 0/4 valid, 0.0 tool accuracy | HISTORICAL; DoD #3 NOT MET |
| Native 3-task cycle | same checkpoint | blocked by 1,074-token prompt > 256 context | HISTORICAL; DoD #4 NOT MET |
| New SFT corpus | `data/sft/tool_use.jsonl` 174 records | corpus present, not trained/evaluated here | IMPLEMENTED DATA; no result claim |
| Proposed G3 acceptance | ≥100 independent held-out tool cases; target ≥95% valid format, ≥80% selection/args | not yet built/measured | PROPOSED TARGET, NOT ACHIEVED |

## 10. Training plan and compute requirements

Historical `reports/SFT_STAGE_SCOPE_2026-10-25.md` scopes continued SFT from
`local_1m_gutenberg` (`--reuse --resume`), but its 5-example assumption is
outdated: the current 174-record corpus is still template-heavy (mostly
calculator) and lacks contamination-split manifests. Recommended next plan
(requires owner authorization before any extended training/paid compute):

1. Build a balanced first-party tool/instruction dataset with explicit
   train/dev/held-out manifests and provenance; include all 7 registered tools,
   multi-step sequences, non-calculator diversity, refusals/approval denials,
   and novel held-out prompts. Keep the 5/174 seed lineage; do not borrow
   third-party weights/tokenizer/SFT.
2. Add a deterministic ≥100-case held-out tool suite (harmless tools:
   arithmetic, data lookup, structured transforms, disposable file inspection,
   bounded multi-step processing) and report valid-format, tool-selection,
   argument accuracy, task success, loop bounds and refusal behavior honestly.
3. Context extension to ≥1024 (RoPE positions trained, not extrapolated) and
   capacity/longer-context comparison justified by evidence; do not assume
   1.2M SFT can match hosted assistants.
4. Train with stop conditions/rollback: preserve base checkpoint; evaluate
   held-out text bpB regression and tool metrics; only promote after independent
   review. Historical CPU estimates in SFT scope: ~6–12 h split SFT-a/b or
   ~8–17 h single stage; GPU measured local_1m tok/s from `LOCAL_FIRST.md`.
   Actual extended training/paid compute is **BLOCKED on owner authorization**.

## 11. Genesis-1 definition-of-done matrix (existing 8 criteria)

| # | Criterion | Current status | Evidence/blocker |
|---|---|---|---|
| 1 | Trained checkpoint with corpus hash + training manifest | **PARTIAL / HISTORICAL** | Clean/gutenberg checkpoints and hashes documented historically, but checkpoint files and local plans absent from repo (`CHECKPOINT NOT ACCESSIBLE`) |
| 2 | Published contamination-free held-out evaluation | **PARTIAL / HISTORICAL** | Clean full eval + Week 1 disjoint eval exist in docs; checkpoint/corpus not reproducible here; Week 1 combined JSON bug corrected going forward |
| 3 | Measured tool-format validity on held-out tool set | **NOT MET** | Historical 0/4 valid; only 4 TOOL_CASES; no trained SFT candidate result |
| 4 | Fixed native-agent task suite completed without bridge/external model | **NOT MET / BLOCKED** | Historical agent prompt 1,074 > 256 context; no tool competence |
| 5 | Accurate model/system card describing limitations | **PARTIAL** | `docs/MODEL_CARD_TEMPLATE.md` filled historically for clean checkpoint; must be refreshed/verified per release and avoid stale claims |
| 6 | No third-party weights/tokenizer/unlicensed data | **IMPLEMENTED STATIC / PARTIAL PROVENANCE** | Code random-init/own tokenizer; historical corpus Gutenberg public-domain claims; dataset registry is template, local manifests absent; no fresh audit |
| 7 | C++ organism loads/uses checkpoint through runtime seam | **NOT MET (SPEC)** | No C++ organism source in these repos; `IModelRuntime` seam C23/C24 SPEC; `aetherius_bridge.py` experimental only |
| 8 | Rollback to previous checkpoint tested | **NOT MET** | Resume tested historically, but no explicit rollback-to-previous-checkpoint test/evidence; base checkpoint retained conceptually in SFT scope only |

## 12. G0–G7 milestone status

| Phase | Status | Evidence / boundary |
|---|---|---|
| G0 Repository & architecture reconciliation | **PARTIAL (audit completed; owner decision open)** | Identical commit/tree verified; ownership map recorded; both repos still duplicate; C++ organism not found; canonical provisional `Genesis-Model` branch; no deletion/migration |
| G1 Dataset & evaluation foundation | **PARTIAL** | Historical eval docs/JSON audited; 174-record SFT inventory counted; combined-metric bug fixed + tested; local corpora/checkpoints absent; no balanced held-out tool suite yet; torch/pytest unavailable here |
| G2 Learning/model improvement | **NOT STARTED / BLOCKED** | No checkpoint accessible; no training authorized; historical 1.2M prototype limitations; plan only |
| G3 Native tools & autonomous agent reasoning | **NOT MET** | Historical 0/4 format; 3-task cycle blocked; proposed 100-case held-out suite not built |
| G4 Organism integration | **NOT STARTED / SPEC** | C++ organism absent/separate; `aetherius_bridge.py` experimental hardcoded Windows/Agent-Bridge/Ollama/owner_authorized proof gap |
| G5 Security/reliability/inference performance | **PARTIAL/SPEC** | Research server lacks auth/streaming/cancellation/session persistence/CORS; checkpoint integrity/rollback not demonstrated; no independent review |
| G6 Genesis-1 release candidate | **NOT READY** | DoD items #3/#4/#7/#8 unmet and #1/#2/#5/#6 historical/partial |
| G7 Advanced capability expansion | **SPEC/RESEARCH ONLY** | Larger models, long context, real vision, speech, native C++, self-evaluation, distributed training, robotics etc. not implemented |

## 13. Remaining technical/security blockers

- Repository ownership/separation unresolved (`Genesis` vs `Genesis-Model`
  identical); owner approval required before migration/rename/history changes.
- Checkpoints, local corpora and run plans absent from GitHub; fresh
  reproduction and rollback tests blocked without authorized local/remote
  artifact provisioning.
- No model with demonstrated instruction/tool-use capability; 0/4 historical
  tool validity and context overflow remain root blockers.
- SFT corpus imbalanced/template-heavy; lacks held-out split/provenance manifest
  and ≥100-case independent tool suite.
- C++ organism/runtime seam absent in these repos; `aetherius_bridge.py`
  hardcoded path, Ollama/Qwen external backend and adapter-provided
  `owner_authorized=True` are not trustworthy production integration.
- Research HTTP server has no auth/CORS/session persistence/streaming/cancel;
  checkpoint rollback not tested; no independent security review.
- Local test environment lacks torch/pytest; existing 32-test suite was not
  rerun here.

## 14. Next executable development batch

1. On `research/genesis-next-development` (Genesis-Model), add a balanced
   held-out tool-evaluation set (≥100 novel cases across all 7 harmless tools,
   including multi-step/refusal cases) and a pure-Python evaluator for
   JSON/schema validity/tool selection/argument accuracy; keep training prompts
   disjoint and record manifest hashes. No training required.
2. Build SFT corpus manifests/splits with provenance and deduplication checks;
   expand non-calculator tool diversity; keep training vs held-out disjoint.
3. Add a pure-stdlib dataset/eval provenance audit command that verifies
   checkpoint availability, manifest hashes and combined-metric consistency;
   extend existing `tests/test_eval_metrics.py` coverage.
4. On an owner-authorized torch environment with local checkpoints, rerun the
   32 existing tests and reproduce clean/Week1 historical baseline reports; then
   run small bounded SFT smoke tests before any extended/paid training.
5. Prepare model-runtime interface contract and security review; keep
   `aetherius_bridge.py` quarantined/experimental and never expose its
   `owner_authorized=True` or Windows path assumptions as production.

## 15. Owner decisions needed before further work

1. Confirm canonical ownership: should `Genesis-Model` remain the model/agent
   layer and `Genesis` be the organism/C++ repository? Approve/decline any
   later history consolidation (no deletion/migration performed).
2. Authorize local/remote checkpoint + corpus access, or authorize reproducing
   baseline training/evaluation on approved hardware (no training was run).
3. Approve a small bounded instruction/tool SFT stage and compute budget after
   balanced corpus + held-out suite are ready; decide whether paid compute is
   allowed (currently none).
4. Decide whether to remove or rewrite `genesis_model/aetherius_bridge.py`
   (hardcoded Agent-Bridge path, Ollama/Qwen backend, owner_authorized=True)
   before any integration; keep external models separate from Genesis core.
5. Decide release gate ownership/independent reviewer for Genesis-1 and whether
   future work proceeds on this isolated branch or a dedicated model repository.

---

**Classification of this work:** G0 audit = read-only/self-reviewed analysis;
G1 aggregation correction = implemented, pure-stdlib tested (2 tests PASS) and
committed on `research/genesis-next-development`; historical experiments =
preserved as historical/not freshly verified; model training/evaluation with
torch = BLOCKED locally (no torch/checkpoint); release = NOT READY.
