# Genesis G2-PREP implementation report

**Baseline verified head:** `31893d89cfe58f261d18774bfc21e7ab0a8967cd`  
**Branch:** `research/genesis-g1-tool-evaluation`  
**Scope:** iPad-only implementation batch. No training, inference, dataset download,
checkpoint recovery, paid compute, live provider, infrastructure provisioning,
merge or release was performed. Synthetic fixtures only.

## 1. Verified repository and commit

- Repository: `jayprophit/Genesis-Model`
- Verified starting commit: `31893d89cfe58f261d18774bfc21e7ab0a8967cd` (tree
  `0ea232f1cdf09bf194765fd055a3da22d003f1d8`)
- Starting CI run `50682278466`: both jobs successful (30 pure Python; CPU
  torch 62 passed, 2 skipped)
- Implementation commit: `7483e54e8fa87073b21acdc4fca4cec3b12d91c8` (tree
  `e7277cb39e522941aedbc70c5f086b56720d2324`), published to the isolated
  research branch after local pure-stdlib verification.
- CI run `50770820872` on that implementation head: **both jobs success** —
  pure-stdlib job `156672785754` 50 tests OK; CPU torch job `156672786315`
  88 passed, 2 skipped (pytest progress) and `MODEL_SCORE_NOT_RUN` confirmed
  for 132 cases.

## 2. Exact code changes and SHA-256 hashes

| File | SHA-256 (post-change) | Purpose |
|---|---|---|
| `genesis_model/checkpoint_intake.py` | `e1b0805ab55a394a067e392ecc905d71a1607aaf3c2d5d24eaed87e8d1f1f2a8` | Pure-stdlib intake states/validation/inventory |
| `scripts/checkpoint_intake.py` | `72a9806288c2e4376c47a9eb463222b857d6438027edb2b0f3e405432071f34f` | Safe local-only hash/structure intake CLI |
| `genesis_model/checkpoint.py` | `e8edd33426101bfde86d614714d58661924b2b804bcc3b2adde1d8fb9c0ecead` | Strict save/load/inspect validation, vocab compatibility, `weights_only=True` |
| `genesis_model/sft_selection.py` | `5d1fc8d81434e2ab98df13ee633c21e91d21bbe576827ce1f97ecd418cd1c05f` | Explicit SFT path/manifest/record/split validation |
| `genesis_model/train.py` | `be94f6bff9fab1f632922716dc42d66339679e4a24d0e4662b2a03ed506a0b51` | Removed implicit demo fallback; explicit SFT/no-SFT guard; manifest recording |
| `scripts/local_train.py` | `87707bc922e038a4286bed430a516189031a42760c944da6bfd42ff6834fef60` | Explicit `--no-sft` or `--sft-path` + `--sft-manifest`; records selection |
| `genesis_model/cli.py` | `5acd1828589418d0114fc5780212c143ab479ba61f41ed5d2e223a3bd5dccb71` | Training CLI explicit SFT manifest / no-SFT weight handling |
| `scripts/train_preset.py` | `fb66b83ba92fa5e0f78352b85d44dda32639be0b6562a89ffc7680f7be6bc99e` | Explicit SFT manifest handling for preset driver |
| `scripts/sft_tool.py` | `26779b075a861001a5c9a114b2440bc6ab9bd3f99b80059f666618b6ff26f05c` | Explicit SFT manifest option; no silent demo/SFT substitution |
| `genesis_model/experiment_manifest.py` | `8a8d12313ce5b32668534fe52e185aecb588256a5f60e3ea8062ff8180f835b3` | `genesis-experiment-manifest/v1` validator/deterministic dry-run |
| `scripts/validate_experiment_manifest.py` | `b0e0ca1eafa298025d48722dd83f493e165977f87794c9195757744e9af016cf` | Pure-stdlib manifest dry-run CLI + synthetic example |
| `genesis_model/inference_evidence.py` | `0eba33fb984ededf7d50c829395d7e03d812a5c448604aa015ccfda72714e126` | `genesis-inference-evidence/v1` schema/validator |
| `.github/workflows/genesis-g1-tests.yml` | `d5f894a9550914b05a318d6f27e59464f79e9c18096a2f3ca794be5ff6ac9042` | Add new pure-stdlib test modules to CI |
| `tests/test_checkpoint_intake.py` | `a18c29759f7987ae70dba792aa0dca286602f93dc2b7d7a6be4f121dcb47ab02` | Intake state/negative tests |
| `tests/test_checkpoint_runtime.py` | `43e67fceaec1736edb3637200b93134c66bd5b7f3c977a086ff344e3a0eea538` | CPU torch save/inspect/load/vocab mismatch tests |
| `tests/test_sft_selection.py` | `e0bbce7158aca696fa123891101947347bc7957b09e17ce1d230ca6b1c2d8099` | SFT explicit/mismatch/eval/dev/conflict tests |
| `tests/test_experiment_manifest.py` | `6aa187ee3726448d3d002a1332bdb45fc557b181255359d7d83b441202f79db1` | Manifest deterministic/negative tests |
| `tests/test_inference_evidence.py` | `17dabf8dac870d1913c8ec9ce615f3b9c73f4e4411d0d6275395807ffb824282` | Hash/auth/path/forged-claim negative tests |
| `tests/test_g2_training_guards.py` | `1f798e4c7fffc7cdc950d427a3bd1329ae234b88597c42a7f06a8d1e3f46bb82` | CPU torch training guard tests |
| `tests/test_training.py` | `391491058016d67e1fb1b2a5fc078ffcceec1c89b51aea011ade7ee117d59368` | Existing test explicitly sets no-SFT weight 0.0 |

Documentation changed/added: `docs/G2_EXPERIMENT_MANIFEST_SCHEMA.md`,
`docs/INFERENCE_EVIDENCE_SCHEMA.md`, `docs/G2_AUTHORIZATION_PACKET.md`,
`docs/INDEPENDENT_FINAL_EVAL_PROTOCOL.md`, `docs/TOOL_EVAL_SCHEMA.md`, and this
report.

## 3. Checkpoint validation rules

- `HASH_ONLY`: hash/size inventory only; **no PyTorch import**, no parsing,
  no deserialization.
- `STRUCTURE_VALIDATED`: strict payload/config/tokenizer/meta/state structural
  validation after an explicit local CPU `torch.load(weights_only=True)`.
- `PROVENANCE_BOUND`: structure valid plus exact plan SHA-256 and shard corpus
  digest checkpoint binding verified via `eval_integrity`; never release-grade.
- `NOT_VERIFIED`: missing/unreadable/unexpected file, unsupported format,
  invalid config/tokenizer/meta/state, vocabulary mismatch, invalid/mismatched
  provenance, size-limit refusal or failed load.
- Strict rules reject unknown/missing fields, bool/non-integer counts, invalid
  config dimensions, tokenizer layout/version/merge errors, tokenizer vocab !=
  model vocab, negative/non-finite metadata, unknown metadata fields and
  non-dict optimizer state. Legacy metadata lacking `training_plan_sha256` is
  accepted with default empty string.
- `inspect_checkpoint` is explicitly documented as tensor-deserializing (not
  metadata-only), uses local CPU `weights_only=True`, returns structure status,
  vocab sizes, load mode and risk note. `weights_only=True` reduces but does not
  eliminate risk from untrusted files.
- No real historical checkpoint was accessed; synthetic payloads and tiny
  temporary checkpoints only.
- `scripts/checkpoint_intake.py` hash-only smoke on a 26-byte synthetic file:
  status `HASH_ONLY`, `torch_used=false`, `deserialized=false`,
  SHA-256 `8b472c1505a27fa8dcfacdc6b2e86a2a7d5414e34f90fe2d5adaaad9ce281d19`.
  Missing file: exit 1, `NOT_VERIFIED`.

## 4. Explicit SFT-selection behavior

- `TrainConfig.sft_weight > 0` with no explicit `sft_paths` now raises before
  creating an output directory; `demo_sft_records()` is never a fallback.
- `sft_paths` with `sft_weight <= 0`, manifest supplied without paths, or
  manifest missing with paths are rejected as contradictory/incomplete.
- `resolve_training_sft_selection` requires explicit `--no-sft` or
  `--sft-path` + `--sft-manifest`. `local_train.py` records `mode`, verified
  path entries, content SHA-256, record counts, manifest hash, effective weight
  and eval/dev exclusion flags in `local_plan.json` and training manifest.
- Selection validation computes actual file SHA-256/record count, parses JSONL
  message structure, checks manifest entry/hash/declared count and manifest
  `records_total`, rejects `data/eval/*`, dev/test/eval filenames and manifest
  entries declaring non-train splits.
- Actual `balanced_v1/train.jsonl` validated explicitly: 118 records, SHA-256
  `9ab7d998b9a109ef202a5a7594562d60ed0fb47c135ad8de4efab360d879d0af`,
  manifest SHA-256 `51481c009cd4175438e8b0c1dcdfc9b3236ded7929d315d863ff856d470fd413`.
- Historical artifacts unchanged: `tool_use.jsonl` `fbd54974…`/174 records,
  eval dev `cf9ff21b…`, eval test `0950fabb…`, dev `912c1871…`.

## 5. Experiment manifest schema

`genesis-experiment-manifest/v1` is documented in
`docs/G2_EXPERIMENT_MANIFEST_SCHEMA.md` and implemented pure-stdlib. It records
experiment ID, source commit/tree, starting mode/base checkpoint, model preset
and strict config, tokenizer/corpus hashes, explicit SFT selection, distinct
train/dev/evaluation split IDs, seed, device/runtime config, bounded budget,
checkpoint/output roots, stop conditions, rollback reference, evaluation
protocol/metric version and owner authorization claim. Unknown/runtime fields
are rejected. A synthetic dry-run is deterministic, has no timestamps, reports
`training_authorized=false`, `training_started=false`, `runtime_observations=null`,
`authorization_effective=false` even when caller claims `APPROVED`; canonical
synthetic dry-run SHA-256 `ad58036bad560cdbc65f7cb997d8ee5bfe271096848a38d6c21559060d61b139`.

## 6. Inference-evidence schema and trust boundaries

`genesis-inference-evidence/v1` is documented in
`docs/INFERENCE_EVIDENCE_SCHEMA.md` and implemented pure-stdlib. It strictly
validates evidence ID/version, exact checkpoint/tokenizer/evaluation-set/case/
output hashes, allowed claimed output source, decoding settings, claimed runtime
fields and safe relative artifact path. Unknown forged fields are rejected.
Every result reports `AUTHENTICATION_UNAVAILABLE`, `authenticated=false`,
`independently_verified=false`, `runtime_claims_verified=false`,
`tool_execution_observed=false`, `release_grade=false`; hash consistency is
reported separately and never promoted to authenticated inference. No inference
or tool execution was run.

## 7. Synthetic fixture results

- Checkpoint intake pure tests: synthetic valid payload accepted; unsupported
  format, bool format, vocab mismatch, missing/unknown config/tokenizer/meta
  fields, negative/non-finite metadata, non-dict payloads and state errors
  rejected; all four intake states and CLI hash-only/size-limit paths tested.
- SFT selection tests: valid 2-record synthetic selection, missing path/manifest,
  hash/count mismatch, malformed records, manifest total error, dev/eval paths,
  non-train manifest split, conflict/no-SFT modes and actual balanced manifest
  validation.
- Manifest tests: deterministic dry-run equality, valid/invalid schemas,
  runtime-field rejection, budget/split/path/SFT/authorization negative cases,
  approved-claim still non-authorizing.
- Inference evidence tests: consistent record valid-but-unauthenticated,
  altered output, hash/case mismatch, missing/forged fields, path traversal
  variants and output-source claims never authenticate.

## 8. Local and CPU CI test results

- **Local pure-stdlib (Python 3.14.7, run before commit): 50 tests OK** —
  `test_eval_metrics` 6, `test_eval_integrity` 16, `test_tool_eval` 6,
  `test_balanced_sft` 2, `test_checkpoint_intake` 5, `test_sft_selection` 5,
  `test_experiment_manifest` 5, `test_inference_evidence` 5.
- Local `torch`, `numpy` and `pytest` unavailable (`ModuleNotFoundError`), so
  CPU torch tests (`test_checkpoint_runtime.py`, `test_g2_training_guards.py`
  plus existing model tests) are delegated to the existing authorized CPU CI
  workflow only after publication.
- CI run `50770820872` on implementation commit
  `7483e54e8fa87073b21acdc4fca4cec3b12d91c8`: both jobs **success**.
  Pure-stdlib job `156672785754`: 50 tests OK plus CLI check
  `MODEL_SCORE_NOT_RUN` (132 cases). CPU torch job `156672786315`:
  pytest progress `88 passed, 2 skipped` (0 failures; 2 existing local-heldout
  skips because local data is absent). No training, paid service, external
  execution or live-provider call occurred in CI.

## 9. Remaining blockers

- Historical `local_1m_clean/genesis.pt` and companion provenance remain
  `CHECKPOINT_NOT_ACCESSIBLE`; Dell/laptop search remains
  `HARDWARE_SEARCH_DEFERRED`.
- Route A recovery remains active; Route B remains unapproved.
- No raw historical 251-document/687-conversation corpus recovered.
- Canonical sealed 112-case set does not exist; independent review
  authentication mechanism unavailable; `release_grade=false`.
- TinyStories remains excluded from native training under strict
  third-party-AI-generated-text policy.
- G2 training remains NOT AUTHORIZED / NOT RUN; actual model scores remain
  `MODEL_SCORE_NOT_RUN`; G3 learned capability remains NOT DEMONSTRATED.
- `.env` in `self-building-ai` remains an owner P0 credential-remediation item;
  no values were read or displayed.

## 10. Recommended G2 activation conditions

1. Owner selects Route A (accessible verified checkpoint/tokenizer/plan/corpus)
   or separately authorizes Route B using an approved licensed corpus; no
   conflation of the routes.
2. Pass checkpoint intake to `STRUCTURE_VALIDATED` plus `PROVENANCE_BOUND` where
   applicable; no release-grade claim until trusted independent review auth
   exists.
3. Provide explicit G2 experiment manifest with approved data/SFT manifest,
   split IDs, budget, stop conditions and rollback reference.
4. Supply a manifest and explicit SFT selection (or explicit `--no-sft`) with
   no implicit demo fallback; training plan must record hashes.
5. Owner authorizes exact compute environment and budget; no paid compute or
   dataset download without approval.
6. After any real run, evaluate with `utf8-target-bytes-v2`, authenticated
   inference evidence (once a trusted verifier exists) and preserve all raw
   results/limitations before any capability claim.
