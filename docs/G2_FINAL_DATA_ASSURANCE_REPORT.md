# Genesis G2 final data-input assurance report

**Repository:** `jayprophit/Genesis-Model`  
**Branch:** `research/genesis-g1-tool-evaluation`  
**Verified baseline/head before edits:** `8596a6eb210045cca9b38d1f3b9e3247b8844507` (tree `383153de35fa758aa1ffdc6bb357d398f7618b9f`)  
**Implementation commit:** `a2991f6ef2e160310a20a6d9b32463f4ee38641c` (tree `b38a8eefb7c10d641f80dbda0c8280962fae3075`)  
**Implementation CI run:** `50773350060` — both jobs success  
**Scope:** narrow final G2 data-input gate only. No training, inference, dataset download, paid compute, checkpoint recovery, merge or release occurred. Synthetic fixtures only.

## 1. Changed files and hashes

| File | SHA-256 | Change |
|---|---|---|
| `genesis_model/train.py` | `4999e33f789d2a126fce67d7490e82246c7bbc3d3ef792dba4332cd79189e054` | Explicit `g2`/`fixture` mode; removed G2 fallbacks; verified data/SFT; manifest consistency gate blocked without authorization |
| `genesis_model/data_provenance.py` | `f94e2443498697ad1f54fdb69e2fbbf28126ba2179937a25949d727faab384b1` | New pure-stdlib training-data manifest validator |
| `genesis_model/experiment_manifest.py` | `e64c7b43cccb18a28af53a4ac5eb381e1cb8c30df47609f0c732579c5705ae1d` | Added `sft_weight`; manifest-to-training consistency checker; execution remains blocked |
| `genesis_model/cli.py` | `b4e843564fe03ea6f22e65c77c22ced9ffec0fef92ac74dc4cb826ff0d375b51` | Explicit training mode/data/SFT/experiment options |
| `scripts/local_train.py` | `0bd55b3fe313a428a88cc0270a871b1282b0d47854cef9150df99d8eb9d21f0a` | Writes `genesis-training-data-manifest/v1`; explicit split; G2 config fields |
| `scripts/train_preset.py` | `e91abb92f87f22e1ed3f2e372407f487a377a0c31bc9a8cb987f295c645a5a91` | Explicit training mode/data/experiment options |
| `scripts/sft_tool.py` | `14be317f5cfa3959ec1873e6fdeff29fb16c7ff9bef1ba70cc158208b5bff53f` | Explicit training mode/data/experiment options |
| `.github/workflows/genesis-g1-tests.yml` | `4dff058abec988d79ebe40269d59b744d2bb47a9f6c9b2a6782d8de525364beb` | Add `test_data_provenance` to pure-stdlib CI |
| `tests/test_g2_training_guards.py` | `f1d0ebccc30131cec0a17a35d7ffabf38d5fa6b53605282c2888077fc0e29a3e` | G2 no-data/no-corpus/fixture label/manifest mismatch/blocked execution tests |
| `tests/test_experiment_manifest.py` | `1da810f43de6b1005954b023290fa1330bb44496b7c31a642138aa8619a4139d` | SFT weight and manifest-to-request disagreement tests |
| `tests/test_data_provenance.py` | `73762d44c597e03f2fd2a67543c3aa43f10d59ed117c8e179f403526f31fbc55` | New pure manifest/hash/eval/shard/synthetic-caption tests |
| `tests/test_training.py` | `a62d49f8487932ed925e1c7fcfe9d2e2941bf1f2e3a95fbc439fe3faabbfe22d` | Existing model tests explicitly use fixture mode |
| `tests/test_local.py` | `34844d5cac738bc5406db6af92e32ed030dc51c8076241fc7c12b0ad939472eb` | Existing local training tests explicitly use fixture mode |
| `docs/TRAINING_DATA_MANIFEST_SCHEMA.md` | `37a951e5def4e337457baa23e5c8a26ce04acb3e69e0b38c74c90f21093a8801` | New schema documentation |
| `docs/G2_EXPERIMENT_MANIFEST_SCHEMA.md` | `290aebd9895fe14f7e823798fc243b724576572a6074c3c5cbaf193101c9ae62` | Added `sft_weight` and consistency checker documentation |
| `docs/G2_AUTHORIZATION_PACKET.md` | `9d29c13a76e9e2a8856a1218cc2a76641b553958712420e60a8b1c038ed521f7` | Added final data-input assurance status note |
| `docs/G2_FINAL_DATA_ASSURANCE_REPORT.md` | (this report) | Final data-input assurance report |

Historical artifacts remained unchanged: `data/sft/tool_use.jsonl` (`fbd54974…`, 174 records), `data/sft/balanced_v1/*` (158 records), `data/eval/tool_use_v1_*` (132 cases, hashes `cf9ff21b…`/`0950fabb…`), previous reports and commits.

## 2. Base corpus selection

- `TrainConfig.training_mode` is explicitly `"g2"` or `"fixture"` (default `"g2"`); unknown values and unset mode fail closed.
- **G2 mode** requires:
  - explicit `data_manifest_path` (`genesis-training-data-manifest/v1`)
  - explicit `training_split_id` matching manifest `split_id`
  - explicit `corpus_paths` or `shard_path`
  - explicit `tokenizer_path` and matching tokenizer SHA-256
- G2 mode **never** uses `DEFAULT_CORPUS`, `genesis_seed.txt`, implicit shape words, `demo_sft_records()` or implicit SFT paths.
- Shape/caption text and `SyntheticShapes` are only included when explicitly declared `synthetic_vision_captions` and `allow_synthetic_vision_captions=True`; otherwise G2 rejects vision training requiring them.
- **Legacy fixture mode** is explicit `training_mode="fixture"`: it retains legacy `DEFAULT_CORPUS`/bundled seed/shape text for tests only and is labelled `g2_evidence=false`, `data_selection.mode="fixture"` in the training manifest. Fixture mode cannot be classified as genuine G2 model training.
- Validation occurs before output directory creation and before any training step; G2 execution is blocked at the trusted-authorization gate after data/manifest consistency checks.

## 3. Dataset manifest enforcement (`genesis-training-data-manifest/v1`)

- Strict schema/fields; `split_role` must `"train"`, `split_id` cannot be dev/test/eval/evaluation/validation.
- `sources` must be non-empty, unique paths and content hashes, exact `{path, sha256, bytes}`; each file must exist and match actual SHA-256 and byte size.
- `data/eval/*` source paths rejected by resolved path/normalized path; `evaluation_hashes` must not overlap any source hash; `excluded_files` must not overlap sources.
- `source_mode="raw_corpus"` requires explicit `corpus_paths` exactly matching manifest sources and no shard fields.
- `source_mode="shard"` requires exact `sha256`, `corpus_digest`, `token_count` matching the actual shard (`sha256_file`, name+SHA-256 digest and `size // 4` tokens) and forbids simultaneous `corpus_paths`.
- Explicit tokenizer file required and SHA-256 must match manifest.
- `synthetic_components` defaults empty; only `synthetic_vision_captions` allowed when explicitly declared and enabled.
- Manifest missing/malformed/mismatch/contamination errors raise `DataProvenanceError` before output artifacts/training.

## 4. Manifest-to-training consistency

- `genesis-experiment-manifest/v1` now includes `sft_weight`, validated against `sft_selection.mode`.
- Added pure `validate_training_request_against_manifest(manifest, request)` checking exact source commit, model preset/config, tokenizer/corpus hashes, starting checkpoint identity, declared training split, SFT selection/weight, checkpoint/output roots and requested budget ceilings.
- Even with matching request and caller-claimed `APPROVED`, reports:
  `authorization_effective=false`, `trusted_training_authorization_gate="UNAVAILABLE"`,
  `execution_blocked=true`, `execution_blocker="TRUSTED_TRAINING_AUTHORIZATION_GATE_UNAVAILABLE"`,
  `training_authorized=false`, `training_started=false`.
- In `train()` G2 mode, manifest consistency is checked against data/SFT/model/out-dir/starting point and then **execution raises `RuntimeError("G2 training execution blocked: trusted training-authorization gate is unavailable ...")`** before output directory creation/training. No trusted gate has been invented or simulated.
- Deterministic synthetic dry-run after adding `sft_weight`: valid, manifest SHA-256
  `3e4ebb6668e73c612b0d1d0bba420fbf88e0ba0eb569866b1aefde6aa60dccaf`,
  `training_authorized=false`, `training_started=false`, `authorization_effective=false`.

## 5. Negative regression coverage

Pure tests cover: missing/mismatched corpus hash, missing manifest/tokenizer, malformed schema/fields/splits, eval path rejection, evaluation-hash/source overlap, excluded-file overlap, raw corpus extra/missing source, shard hash/corpus-digest/token-count mismatch, contradictory shard+corpus selection, undeclared synthetic vision captions, experiment manifest invalid runtime fields/budget/split/SFT weight, manifest-to-request disagreements, approval claims never authorizing, and blocked execution.

CPU torch tests cover: G2 default requires data manifest before output; G2 requires explicit corpus/shard; fixture mode labelled non-G2; valid verified data+manifest still blocked before output; model-config mismatch rejected before output; existing explicit no-SFT selection recording; checkpoint runtime strict validation.

## 6. Verification outcomes

- Local pure-stdlib (Python 3.14.7): **59 tests OK** —
  `test_eval_metrics` 6, `test_eval_integrity` 16, `test_tool_eval` 6,
  `test_balanced_sft` 2, `test_checkpoint_intake` 5, `test_sft_selection` 5,
  `test_experiment_manifest` 7, `test_inference_evidence` 5,
  `test_data_provenance` 7.
- CPU torch CI run `50773350060` on implementation commit
  `a2991f6ef2e160310a20a6d9b32463f4ee38641c`: **both jobs success**.
  Pure job `156681227789`: 59 tests OK plus CLI check
  `MODEL_SCORE_NOT_RUN` (132 cases). CPU torch job `156681227480`:
  pytest progress **102 passed, 2 skipped** (0 failures; 2 existing
  local-heldout skips because local data is absent).
- Local `torch`/`numpy`/`pytest` remain unavailable (`ModuleNotFoundError`);
  CPU torch verification occurred only in authorized GitHub Actions test CI.
- No training, inference, download, paid service, external execution or live-provider call occurred.

## 7. Remaining blockers and preserved decisions

- Historical checkpoint remains `CHECKPOINT_NOT_ACCESSIBLE`; Route A recovery active; Dell/laptop search `HARDWARE_SEARCH_DEFERRED`; Route B unapproved.
- Canonical proposed 112-case final evaluation unchanged; no independent set exists; independent review authentication unavailable, `release_grade=false`.
- TinyStories remains excluded from native training under strict third-party-AI-generated-text policy.
- G2 training remains NOT AUTHORIZED / NOT RUN; actual model score `MODEL_SCORE_NOT_RUN`; G3 learned capability NOT DEMONSTRATED.
- No trusted training-authorization gate exists; execution must remain blocked.
- `self-building-ai/.env` remains owner P0 credential-remediation item; no secret values inspected.
