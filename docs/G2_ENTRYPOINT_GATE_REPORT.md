# G2 final entrypoint authorization gate report

**Repository:** `jayprophit/Genesis-Model`  
**Branch:** `research/genesis-g1-tool-evaluation`  
**Verified baseline/head before edits:** `4cfd4d3f78c312d7e46d96b97a675a94ce4762ae` (tree `2f273ceae3b0bc932d0b2c67989e3814b5ae1b48`)  
**Implementation commit:** `7952fc19113718d75205cd022f5f6b1fdb34efde` (tree `439a47ff999d90a70330510f76460aa7615b9f3e`)  
**Implementation CI run:** `50777565584` — both jobs success  
**Scope:** narrow final entrypoint-gate correction only. No training, inference, dataset download, paid compute, checkpoint recovery, merge or release occurred.

## 1. Changed files and SHA-256

| File | SHA-256 | Change |
|---|---|---|
| `genesis_model/g2_entrypoint.py` | `a19efea022f334fd7400e9279f3997f0eebc5563e505c372b9dd62c60965f791` | New pure-stdlib always-closed G2 authorization guard and read-only dry-run report |
| `scripts/local_train.py` | `b4d2506d2cafb989e59fbacf0537e99333a8daa19d50820b534ff0f97bbe8541` | Authorization preflight before any output/preparation; explicit `--dry-run` read-only route |
| `.github/workflows/genesis-g1-tests.yml` | `822822f8e170d4aad8902c2db2c4a0139d5ee6cf267154bae96b5fda4dc5bade` | Adds pure policy test module |
| `tests/test_g2_entrypoint_policy.py` | `63a7189095ef1683bbf3910c271217be75d870e43199f67c659b3ab62d6ef867` | Pure tests for always-closed authorization and deterministic dry-run report |
| `tests/test_g2_entrypoint.py` | `a30bb10de9523c64b22deb2f19ff7b74145e7af903732ef563809a8cc49ba17e` | CPU torch entrypoint tests for no output creation/artifact preservation/dry-run read-only behavior |
| `docs/G2_ENTRYPOINT_GATE_REPORT.md` | (this report) | Final entrypoint gate report |

## 2. Resolution of remaining issue

`scripts/local_train.py` now calls the pure G2 authorization guard
**immediately after argument parsing and before**:

- output-directory creation,
- tokenizer training or saving,
- shard creation/overwrite,
- shard/data manifest writing,
- local plan writing,
- checkpoint loading/saving,
- optimizer execution or model training.

The guard reports `TRUSTED_TRAINING_AUTHORIZATION_GATE_UNAVAILABLE` and refuses
with `G2 training refused before file preparation`. It never accepts
caller-supplied approval/claim text as authorization.

## 3. Read-only validation route

`scripts/local_train.py --dry-run` provides an explicitly labelled
non-training validation report (`status: DRY_RUN_VALIDATION_ONLY`) after read-only
argument/SFT/corpus validation. It sets:

`files_written=false`, `tokenizer_trained=false`, `shard_created=false`,
`checkpoint_written=false`, `training_started=false`,
`training_authorized=false`, `authorization_effective=false`,
`authorization_status=UNAVAILABLE`.

It does not create an output directory or tokenizer/shard/plan/checkpoint files
and does not authorize data preparation.

## 4. Other training entrypoints reviewed

- `genesis_model/train.py`: G2 validation/consistency gate runs before
  `out_dir.mkdir`, dataset/optimizer loop and any training step; no file writes
  occur in the G2 path before the gate refuses.
- `genesis_model/cli.py` train command: constructs config and calls `train()`;
  no output-file writes before the guarded function.
- `scripts/train_preset.py`: reads config and calls `train()`; no output-file
  writes before the guarded function.
- `scripts/sft_tool.py`: loads base checkpoint read-only and calls `train()`; no
  output-file writes before the guarded function.
- `scripts/tokenize_corpus.py` is a standalone explicit data-prep utility, not a
  training entrypoint; it was not modified or treated as authorized by this
  batch.

## 5. Regression tests added

- Pure `test_g2_entrypoint_policy.py`: guard always refuses with/without
  caller-supplied `APPROVED` claims; exact blocker constant; deterministic
  dry-run report with no timestamp and all write/train flags false.
- CPU torch `test_g2_entrypoint.py` using temporary directories:
  - refused G2 local_train invocation does not create requested output dir
  - existing tokenizer/shard/manifest/plan/checkpoint remain byte-identical
  - reuse/trust-shard/claimed-manifest options cannot modify existing run files
  - read-only `--dry-run` does not create output dir or modify existing files
  - report statuses/flags truthfully mark no files/tokenizer/shard/training
- Existing fixture mode tests remain explicit `training_mode="fixture"` and
  labelled `g2_evidence=false`.

## 6. Verification outcomes

- Local pure-stdlib (Python 3.14.7): **61 tests OK** — previous 59 plus 2
  `test_g2_entrypoint_policy` tests.
- CPU torch CI run `50777565584` on implementation commit
  `7952fc19113718d75205cd022f5f6b1fdb34efde`: **both jobs success**.
  Pure job `156695429994`: 61 tests OK plus CLI `MODEL_SCORE_NOT_RUN` check
  (132 cases). CPU torch job `156695429454`: pytest progress **109 passed,
  2 skipped** (0 failures; 2 existing local-heldout skips with absent data).
- Local torch/numpy/pytest remain unavailable (`ModuleNotFoundError`); CPU
  verification occurred only in authorized GitHub Actions test CI.
- No model training, inference, dataset download, paid service or live provider
  occurred.

## 7. Preserved decisions and freeze

- Historical checkpoint remains `CHECKPOINT_NOT_ACCESSIBLE`; Route A active;
  Dell/laptop search `HARDWARE_SEARCH_DEFERRED`; Route B unapproved.
- Canonical proposed 112-case independent evaluation remains unchanged; no
  final set exists; independent review authentication unavailable.
- TinyStories remains excluded from native training under strict policy.
- G2 training remains NOT AUTHORIZED / NOT RUN; actual model score
  `MODEL_SCORE_NOT_RUN`; G3 learned capability NOT DEMONSTRATED.
- **G2-PREP is marked frozen after this verified batch unless an independent
  review establishes another material defect.**
- `self-building-ai/.env` remains owner P0 credential remediation; no values
  were read or displayed.
