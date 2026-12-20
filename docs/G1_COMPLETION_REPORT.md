# Genesis G1 completion report — evaluation integrity and G3 benchmark foundation

> **Assurance correction (see `docs/G1_FINAL_ASSURANCE_REPORT.md`):** the
> 66-case test split is training-excluded but publicly committed and therefore
> development-visible, NOT an independently blind final set. A valid plan is
> only plan-level evidence; checkpoint binding plus trusted authenticated
> independent review are required for `release_grade`. A matching unsigned
> review record establishes only `REVIEW_RECORD_CONSISTENT`, and the release
> gate stays blocked because no trusted review-auth mechanism is available.
> Evaluator caller-supplied fields are explicitly untrusted, and the balanced
> SFT manifest note now says 158 records (118 train + 40 dev). Historical
> sections below are preserved with these corrections.

**Branch:** `research/genesis-g1-tool-evaluation` from verified `1d640986bfa7a63700e9a7840a5cb331eebd2761`
**Status:** implemented, pure-Python tests passed, historical reports preserved.
No training, paid compute, live-provider calls, external execution, merge or
release was performed. `jayprophit/Genesis`, `Agent-Bridge`, `Pi-Agent` and
`Aetherius OS` were not modified. Independent review is NOT DONE.

## 1. Task A — metric integrity (implemented)

- `genesis_model/tokenizer.py`: added `token_bytes`, `decode_bytes`,
  `byte_length` for exact byte-level expansion of byte tokens, special tokens
  and recursive BPE merges without Unicode replacement-character loss.
- `genesis_model/eval.py::perplexity`: bits-per-byte now uses exact UTF-8 bytes
  of the scored prediction targets (`chunk[1:]`), excluding the context-only
  `chunk[0]`; no `len(tokenizer.decode(chunk))` character counting. Partial
  final blocks, merged tokens and multibyte text use the same target token ids
  as the negative-log-likelihood numerator. Returns `nats_total`, consistent
  `scored_tokens`/`blocks`/`bytes`, and `metric_version:
  "utf8-target-bytes-v2"`. Missing/short text returns zero counts with `None`
  loss/perplexity/bits-per-byte; non-finite loss or non-positive `block_size`
  raises.
- `genesis_model/eval_metrics.py`: `combine_per_file_metrics` prefers raw
  `nats_total` over rounded per-file `loss`, aggregates scored tokens/bytes
  and produces weighted loss/perplexity/bits-per-byte; empty/unscored rows
  with `loss: None` return `None` claims. Malformed, negative, non-finite,
  contradictory or inconsistent zero-scored rows now raise `ValueError`.
- **Historical metrics are not rewritten.** Existing bits-per-byte JSON figures
  (clean `local_1m` 1.638118, Week 1 gutenberg 2.119/2.496/2.870) were computed
  with the older character-count/context-token formula and are preserved as
  historical records; they are **not directly comparable** to the new v2
  metric and require remeasurement when checkpoints/corpora or authorized
  compute are available. No corrected historical values are invented.

## 2. Task B — fail-closed contamination reporting (implemented)

- New pure-stdlib `genesis_model/eval_integrity.py` with statuses:
  `VERIFIED_DISJOINT`, `OVERLAP_DETECTED`, `UNVERIFIED_MISSING_PROVENANCE`.
- `load_training_plan` validates JSON, non-empty `sources`, and 64-hex SHA-256
  entries; missing/unreadable/malformed plans are unverified.
- `scripts/eval_heldout.py` now refuses release-grade evaluation unless plan,
  content-disjointness, checkpoint binding (plan SHA-256 + shard digest in
  checkpoint metadata) and matching independent-review attestation all pass;
  `--allow-unverified-diagnostic` is explicit and emits
  `evaluation_status: UNVERIFIED_DIAGNOSTIC`, `release_grade: false` with
  notes; overlap and binding mismatch are refused. Report separates
  `plan_status`, `content_disjoint`, `checkpoint_binding`,
  `independent_review` and near-duplicate limitation (`exact_content_sha256`;
  normalized/near-duplicate checking unavailable from hash-only plans).
- Pure tests cover missing plan, malformed JSON/sources/hashes, renamed
  duplicate detection and valid disjoint verified plans.

## 3. Task C — novel G3 tool-use corpus (implemented)

- `scripts/build_tool_eval_dataset.py` deterministically creates
  `data/eval/tool_use_v1_dev.jsonl` (66) and `tool_use_v1_test.jsonl` (66):
  **132 cases** with schema `tool-eval/v1`, documented in
  `docs/TOOL_EVAL_SCHEMA.md`, manifest in
  `data/eval/tool_use_v1_manifest.json`.
- Coverage per split: all 7 registered tool families (47 single-tool), 5
  multi-step, 6 result-interpretation, 4 structured-refusal, 2
  unavailable-tool, 1 invalid-request, 1 loop-bound. Prompts use independent
  task families/phrasing and are disjoint from historical SFT prompts and
  across dev/test; expected answers/calls live only in the private `expected`
  field. Test split is separate from dev, excluded from SFT prep, but publicly
  committed and therefore development-visible (not independently blind).
- Limitation: synthetic cases verify deterministic contract behavior; they do
  not prove open-ended reasoning. Template-expansion overlap checks use prompt
  normalization/hashes; near-duplicate semantics require future manifest work.

## 4. Task D — pure-Python evaluation CLI (implemented)

- `genesis_model/tool_eval.py` + `scripts/eval_tool_cases.py`: no PyTorch
  import; scores recorded outputs JSONL against cases. Supports format
  validity, exact tool selection, exact/subset argument correctness, task
  completion, refusal correctness, multi-step success, loop-limit compliance,
  timeout compliance, invalid tool-call detection; reports numerators and
  denominators (not only percentages). Outputs JSON + Markdown with checkpoint
  identity, output source, evaluation-set SHA-256 and per-case statuses.
- No `--outputs` -> `MODEL_SCORE_NOT_RUN` (no checkpoint/inference claimed).
  Synthetic fixture runs are labelled `SYNTHETIC_FIXTURE_RESULTS`;
  non-synthetic caller-supplied outputs are `RECORDED_OUTPUT_RESULTS_UNVERIFIED`
  with explicit trust boundaries (authenticated model inference/real tool
  execution/independent task success NOT AVAILABLE). Parser-level synthetic
  tests are separate from actual model evaluation (actual model score NOT RUN).

## 5. Task E — balanced SFT preparation (implemented)

- `scripts/prepare_balanced_sft.py` generates deterministic first-party
  `data/sft/balanced_v1/train.jsonl` (118 records) and
  `dev.jsonl` (40 records) plus `manifest.json`. Historical
  `data/sft/tool_use.jsonl` is preserved byte-for-byte (`historical_seed_sha256`
  in manifest).
- Coverage: all 7 tools in train/dev; 14/4 multi-step; 12/4 structured refusal
  and approval-denial; 8/2 error correction; 8/2 invalid-request; assistant
  tool calls rendered as native `<|tool_call|>...<|/tool_call|>` content so the
  existing `apply_chat_template` supervises them. Prompt overlap checks against
  historical SFT and both eval splits pass (0 overlaps); train/dev disjoint.
- Manifest records provenance (deterministic own synthetic data, no third-party
  data/weights/distillation), hashes, counts and split policy. 158 records are
  a small inspectable preparation corpus, not sufficient-scale evidence.

## 6. Task F — test results and limits

- Pure-stdlib local tests: `tests.test_eval_metrics` (2),
  `tests.test_eval_integrity` (8), `tests.test_tool_eval` (4),
  `tests.test_balanced_sft` (2) — **16 tests PASS**, exit 0 (run time ~0.17 s
  local).
- `py_compile` passed for modified/new Python files (tokenizer, eval,
  eval_metrics, eval_integrity, tool_eval scripts/tests).
- Existing 32-test PyTorch suite: **NOT RUN locally** because torch/pytest
  absent in this iPad environment. Added `.github/workflows/genesis-g1-tests.yml`
  for ordinary free GitHub Actions on the isolated branch: a stdlib job and a
  torch CPU `pytest tests` job. Workflow result is reported separately in the
  final chat; no model training/checkpoint download/paid service is used.
- Synthetic evaluator results are explicitly labelled and are not model scores;
  actual model-generated results are NOT RUN (no checkpoint/inference).

## 7. Task G — G2 training decision inputs

Prepared in `docs/G2_TRAINING_DECISION_PROPOSAL.md`: checkpoint requirements,
dataset/licence constraints, model/context (256→1024), CPU/GPU estimates,
stop conditions, before/after evaluation, checkpoint retention/rollback,
learning criteria, and distinct treatment of historical Gutenberg
`local_1m_gutenberg` vs `local_1m_clean`. No extended SFT is authorized.

## 8. Updated G0–G7 and Genesis-1 DoD status

| Area | Status after G1 batch |
|---|---|
| G0 Ownership/architecture | PARTIAL — audit recorded; Genesis/Genesis-Model still identical commit; owner decision required; no canonical structure changes |
| G1 Evaluation foundation | IMPLEMENTED/TESTED pure-Python foundations; historical checkpoint/corpus still inaccessible; new v2 metric needs historical remeasurement; balanced SFT prep + 132-case eval suite present |
| G2 Learning improvement | BLOCKED — no checkpoint/compute authority; proposal ready |
| G3 Native tools | FOUNDATION READY (132-case suite + pure evaluator + parser tests); **model-generated score NOT RUN**, learned capability still NOT MET |
| G4 Organism integration | NOT STARTED/SPEC; experimental bridge still quarantined |
| G5 Security/reliability | PARTIAL/SPEC; no new production integration |
| G6 Genesis-1 release | NOT READY |
| G7 Advanced expansion | SPEC/RESEARCH ONLY |

Genesis-1 8-criteria matrix unchanged in substance: #1/#2 historical partial
(checkpoint not accessible; bpb semantics now explicitly changed), #3/#4 not
met (model score not run), #5 partial, #6 static partial, #7 spec/not met, #8
rollback not demonstrated.

## 9. Remaining blockers and next executable batch

Blockers: ownership confirmation; checkpoint/corpus/plan access; authorized
torch environment/compute; model tool capability; C++ organism; independent
review. Next batch: run torch CI/tests and baseline reproduction on authorized
environment; compute v2 remeasurements for historical checkpoints; run bounded
G2 SFT smoke/full comparison only after approval; evaluate model outputs via
`scripts/eval_tool_cases.py` on the 66-case withheld split; review G4 bridge
security before any integration.
