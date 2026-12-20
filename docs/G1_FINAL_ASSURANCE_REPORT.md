# Genesis G1 final assurance and G2 readiness report

**Repository/branch:** `jayprophit/Genesis-Model` / `research/genesis-g1-tool-evaluation`  
**Verified baseline before edits:** `8923b636f4cc2fc956996c13ffa788fda380f863`  
**Scope:** bounded correction/readiness batch; no training, checkpoint access,
paid compute, live provider, external execution, merge or release. Other
repositories (`Genesis`, `Agent-Bridge`, `Pi-Agent`, `Aetherius OS`) were not
modified. Independent human review is NOT DONE.

> **Release-gate correction:** a hash-consistent caller-supplied review record
> now produces only `REVIEW_RECORD_CONSISTENT`; because no trusted reviewer
> authentication mechanism is available, `verified`/`authenticated` remain
> false and `release_grade` is false for every report. No caller-supplied
> reviewer fields or signatures can enable the release gate.

## A. Evaluation classification and genuinely withheld final protocol

- Reclassified the committed 66-case test split in
  `data/eval/tool_use_v1_manifest.json` as
  `TRAINING_EXCLUDED_DEVELOPMENT_VISIBLE_TEST_NOT_INDEPENDENTLY_BLIND`; dev is
  `DEVELOPMENT_VISIBLE`. It is training-excluded but publicly accessible, not
  an independently blind final benchmark. Existing dev/test files and their
  SHA-256 hashes are unchanged (`cf9ff21b…` dev, `0950fabb…` test).
- Added `docs/INDEPENDENT_FINAL_EVAL_PROTOCOL.md`: proposes a separately
  controlled, sealed **112-case (minimum 100)** final set with category/tool
  coverage, custody rules, one-shot freeze/evaluation, runtime-evidence
  requirements, and predetermined proposed acceptance criteria subject to
  owner approval. **The final set does not yet exist, is not secured and has
  not been independently reviewed; no final score is claimed.**

## B. Fail-closed metric aggregation

- `genesis_model/eval_metrics.py` now rejects with `ValueError`:
  negative/non-integer/bool counts (`tokens`,`blocks`,`scored_tokens`,`bytes`);
  missing/non-object rows; NaN/infinite/negative `loss`/`nats_total`;
  positive scored tokens with no loss/NLL; blocks=0 or bytes=0 when scored>0;
  scored tokens > tokens; inconsistent `loss` vs `nats_total`; and zero-scored
  rows claiming non-null loss, nonzero NLL/blocks/bytes or derived metrics.
- Exact raw `nats_total` weighting, exact UTF-8 target-byte aggregation,
  cross-file sums and finite weighted loss/perplexity/bits-per-byte retained.
- Added negative, boundary and deterministic property-style regression tests
  in `tests/test_eval_metrics.py` and `tests/test_eval_integrity.py`; added
  CPU torch block-boundary/byte-accounting test `tests/test_eval_boundaries.py`
  (excludes context token, exact scored targets for full/capped blocks).
- Historical reports and old metric values are unchanged; no corrected
  historical numbers were invented.

## C. Checkpoint and training-plan provenance

- `scripts/local_train.py` now writes plan schema `genesis-training-plan/v2`
  with `corpus_digest`, `tokenizer_sha256`, `shard_sha256`,
  `shard_manifest_sha256` and **`checkpoint_corpus_sha256`** (shard digest
  matching `CheckpointMeta.corpus_sha256`). After writing the plan, it sets
  `TrainConfig.training_plan_sha256`; `genesis_model/checkpoint.py` records
  `training_plan_sha256` in `CheckpointMeta` (default empty for old files).
- `genesis_model/eval_integrity.py` now separates:
  1. `plan_status` — syntactically valid plan;
  2. `content_disjoint` — exact held-out digest absent from plan sources;
  3. `checkpoint_binding` — exact plan file SHA-256 and shard corpus digest
     match checkpoint metadata (`VERIFIED`, `MISMATCH` or `UNVERIFIED`);
  4. `independent_review` — a supplied review record's claimed reviewer and
     hashes can establish only `REVIEW_RECORD_CONSISTENT`; authenticated
     independent review (`INDEPENDENT_REVIEW_VERIFIED`) requires a trusted
     mechanism establishing reviewer identity, independence and approval.
     None is available, so `verified`/`authenticated` are always false and
     forged names, unsigned matching records and caller-supplied signatures
     cannot verify a review.
- Statuses: `UNVERIFIED_MISSING_PROVENANCE`, `OVERLAP_DETECTED`,
  `PLAN_CONTENT_DISJOINT`, `CHECKPOINT_BINDING_MISMATCH`,
  `CHECKPOINT_BOUND_DISJOINT`,
  `CHECKPOINT_BOUND_DISJOINT_REVIEW_RECORD_CONSISTENT`.
  **`release_grade` is false in all current states; the release gate is
  blocked until trusted authenticated independent review exists.**
- `scripts/eval_heldout.py` inspects checkpoint metadata, computes plan
  SHA-256, accepts optional `--review-attestation` as a consistency record
  only, refuses overlap and binding mismatch, has no `release_grade: true`
  output path, and permits `--allow-unverified-diagnostic` only with
  explicit `UNVERIFIED_DIAGNOSTIC` / `release_grade: false` output and blocker
  fields. Legacy plans/checkpoints lacking binding fields remain diagnostic.

## D. Evaluator trust boundaries

- `genesis_model/tool_eval.py` requires explicit `output_source` (missing or
  blank raises) and records trust boundaries on every report:
  caller-supplied output source, unverified inference, NOT OBSERVED tool
  execution, UNVERIFIED runtime steps/timeouts, NOT AVAILABLE independent task
  success, and substring checks as recorded-text contract only.
- `scripts/eval_tool_cases.py` reports:
  `MODEL_SCORE_NOT_RUN` (no outputs) / `SYNTHETIC_FIXTURE_RESULTS` (labelled
  synthetic parser fixtures) / `RECORDED_OUTPUT_RESULTS_UNVERIFIED` (all
  non-synthetic caller-supplied outputs, even if labelled `model_generated`;
  no authenticated inference verifier exists here). `checkpoint_id` is
  labelled caller-supplied/unauthenticated. Markdown includes trust boundaries.
- Self-reported `steps_executed`/`timed_out` and substring matches are never
  counted as independent proof of runtime behavior or task success. Synthetic
  parser tests, user-supplied recorded-output scoring, authenticated
  inference scoring, real tool outcomes and independently observed task
  success remain distinct; only the first two have implemented evidence now.

## E. SFT bookkeeping correction

- Corrected balanced SFT manifest note from 156 to **158 records (118 train +
  40 dev)** and added `records_total: 158` in both generator and manifest.
- Verified all file SHA-256 hashes, record counts, tool-call counts, category
  counts, split membership and zero-overlap assertions against actual files
  (`tests/test_balanced_sft.py`); historical `data/sft/tool_use.jsonl` remains
  byte-identical at 174 records (`fbd54974…`). No training data was expanded.

## F. Verification

- Local pure-Python suite: **27 tests PASS** — `test_eval_metrics` (6),
  `test_eval_integrity` (13), `test_tool_eval` (6), `test_balanced_sft` (2);
  `py_compile` passed for all changed Python files; CLI no-output smoke check
  reports `MODEL_SCORE_NOT_RUN` with 132 cases and trust-boundary fields.
- CPU-PyTorch suite runs through the existing authorized free
  `.github/workflows/genesis-g1-tests.yml`; final workflow run result is
  recorded in the handoff/final chat. No training, paid service, live provider
  or checkpoint download used.
- **Model-generated capability results remain NOT RUN**; no trained-model
  improvement is claimed.

## G. G2 authorization packet

`docs/G2_AUTHORIZATION_PACKET.md` defines two mutually exclusive owner
choices:

- **Option A — Resume existing experimental checkpoint:** requires accessible
  checkpoint/tokenizer/plan/shard provenance; 1,217,664-param `local_1m`,
  context target 1024, ≤2 GPU-h/≤8 CPU-h, ≤2M supervised tokens, ≤200 steps,
  bounded SFT on balanced train, stop/rollback/before-after procedure and
  unresolved artifact/hardware/licensing unknowns.
- **Option B — Clean from-scratch baseline:** requires licensed corpus and
  authorized compute; 1,217,664-param fresh model, context target 1024,
  10–20M tokens, ≤4 GPU-h/≤24 CPU-h, ≤20M tokens/≤2,500 steps, protected
  heldout, stop/rollback/before-after and unresolved data/licence/compute
  unknowns.

Neither option is authorized; tasks that cannot start until owner provides
artifacts/compute/authorization are listed explicitly, along with owner
decision checklist. Predetermined final-eval criteria require owner approval.

## Status matrix

| Area | Status |
|---|---|
| G0 ownership/architecture | PARTIAL — canonical ownership decision still owner action; no repo changes |
| G1 evaluation foundation | IMPLEMENTED/TESTED — assurance + release-gate corrections; CI-tested; release-grade gate blocked pending trusted authenticated review; sealed ≥100-case final set DOES NOT EXIST |
| G2 learning improvement | BLOCKED — Option A/B packet ready; no checkpoint/corpus/compute authorization |
| G3 learned tool competence | NOT DEMONSTRATED — model score NOT RUN; recorded-output parser scoring only |
| G4 organism integration | NOT STARTED |
| G5 security/reliability | PARTIAL/DIAGNOSTIC ONLY |
| G6 Genesis-1 release | NOT READY |
| G7 advanced research | SPEC ONLY |
