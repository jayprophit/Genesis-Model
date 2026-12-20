# G2 bounded training decision proposal (NOT AUTHORIZED / NOT RUN)

> **Read with `docs/G2_AUTHORIZATION_PACKET.md` (current decision request).**
> This file is the earlier historical proposal; the packet gives the
> mutually exclusive Option A (resume accessible checkpoint) and Option B
> (clean from-scratch baseline) with required hashes, budgets, stop/rollback
> and unresolved decisions. The 66-case public test split is development-visible
> (training-excluded but not independently blind); no ≥100-case sealed final
> set exists yet.

Status: proposal only. No extended training, paid compute, checkpoint download,
live provider or external execution is authorized. Historical checkpoints/data
are not in the repository (CHECKPOINT NOT ACCESSIBLE).

## 1. Checkpoint distinction and requirements

- **Historical `local_1m_gutenberg`**: 1,217,664 params, 1,220 steps,
  9,994,240 tokens, Gutenberg 13-book shard, text_ce 3.5639; Week 1 held-out
  baseline and 0/4 tool validity / 1,074-token context block. Keep as baseline.
- **Historical `local_1m_clean`**: 1,217,664 params, 2,441 steps, 19,996,672
  tokens, clean 57-file shard, text_ce 3.4716; clean held-out bpb 1.638118
  (old metric v1; needs v2 remeasurement). Do not conflate with gutenberg.
- Required before any G2 run: accessible checkpoint file plus its
  `local_plan.json` (valid source SHA-256 list) and tokenizer; or authorization
  to reproduce a baseline from scratch on approved compute. `scripts/eval_heldout.py`
  now refuses release-grade eval without valid provenance.

## 2. Dataset sizes/licences and split policy

- Existing `data/sft/tool_use.jsonl` (174 records) preserved as historical
  input; it is heavily calculator-biased and lacks per-split manifests.
- New deterministic `data/sft/balanced_v1/` train 118 + dev 40 records
  (158 total), own synthetic data, no third-party text/weights/distillation;
  all 7 tools, multi-step/refusal/error/invalid categories; prompt hashes
  disjoint from historical seed and from `data/eval/tool_use_v1_*`.
- Held-out test split `data/eval/tool_use_v1_test.jsonl` (66 cases) is
  training-excluded but publicly committed/development-visible, not
  independently blind; never train on `data/eval/*`. Before training, add
  manifest hash/provenance locking and rerun overlap audit including any newly
  expanded prompts. 158 records is a small preparation set, not proof of
  sufficient training scale; expansion requires a documented generator/manifest.

## 3. Model/context and memory/compute

- Existing architecture `local_1m`: 1–4 layers/width 128–256 presets; historical
  `local_1m` context 256; Week 1 agent prompt ~1,074 tokens. G2 must use a
  longer trained context (target ≥1024, e.g. `local_3m`/`local_6m` config)
  rather than naive extrapolation; RoPE scaling/position training must be
  validated.
- Historical measured local host: GTX 1050 Ti 4 GB, FP32 Pascal, `local_1m`
  ~20M tokens in 8–12 min (~28–41k tok/s short-run), `local_3m` ~60M tokens in
  30–40 min; historical SFT scope CPU estimates ~6–12 h split SFT or ~8–17 h
  single stage (seq1024 batch16), memory risk at seq1024 batch32 (use batch16
  or smaller). These are planning figures, not guarantees; actual VRAM/RAM
  depends on config, sequence length and tokenizer.
- No paid compute is assumed; any GPU rental or long run requires owner
  approval and budget. Start with tiny/1-step smoke tests on an authorized
  environment; verify optimizer/resume/rollback before longer runs.

## 4. Proposed bounded experiment (only after authorization)

1. Reproduce baseline on accessible `local_1m` checkpoint with v2 metrics on
   clean/Week1 held-out sets and new 132-case tool suite (model score via
   `scripts/eval_tool_cases.py`, reports reference-measured only).
2. Candidate A (resumed SFT): initialize from historical checkpoint only with
   valid provenance; train on balanced_v1 train split + historical seed if
   license/provenance confirmed; context extended to 1024; fixed small step
   budget with stop conditions. Candidate B (new-from-scratch) only if
   ownership/license and compute justify; do not overwrite base checkpoint.
3. Stop conditions: non-finite loss, memory ceiling, fixed step/token cap,
   timeout, or degradation beyond held-out bpb regression threshold; always
   checkpoint and preserve base.
4. Evaluation before/after on unchanged held-out text (v2 metric) and withheld
   test split (66 cases); report numerators/denominators, model identity,
   evaluation-set hash, checkpoint/source revision and exact commands.
5. Promote only if measured task success/tool validity improve over baseline
   on disjoint data without catastrophic held-out regression; else record
   failure honestly and roll back.

## 5. Checkpoint retention and rollback

- Keep base checkpoint and training manifest immutable; write candidate to a
  new run directory; record SHA-256 of checkpoint/config/tokenizer/corpus plan.
- Test explicit rollback to base checkpoint (reload + eval reproduction) before
  claiming G2/G6; resume is not the same as tested rollback.
- Never commit checkpoints/large corpora automatically to GitHub.

## 6. Decision requested

Owner must decide: (a) provide/authorize access to historical checkpoint and
local corpus/plan, or approve reproduction compute; (b) approve small bounded
continued-SFT vs new-from-scratch candidate and budget; (c) confirm balanced_v1
synthetic data licensing/ownership and whether to expand it; (d) confirm
whether `Genesis-Model` remains canonical model/agent repo while `Genesis`
becomes organism repo. No training will start without explicit approval.
