# `genesis-experiment-manifest/v1` (configuration only)

Implemented by `genesis_model/experiment_manifest.py` and
`scripts/validate_experiment_manifest.py` (pure stdlib; no PyTorch).

The manifest is **immutable experiment configuration**. Runtime observations,
timestamps, losses, actual token counts and results belong in separate run
records. A valid manifest never authorizes or starts training.

## Required fields

| Field | Rule |
|---|---|
| `schema` | `genesis-experiment-manifest/v1` |
| `experiment_id` | non-empty identifier `[A-Za-z0-9][A-Za-z0-9._-]{2,127}` |
| `source_commit` | exact 40-hex Git commit |
| `source_tree` | optional 40-hex Git tree |
| `starting_point` | `{"mode": "historical_resume"|"fresh_baseline", "base_checkpoint": null | {"sha256": 64-hex, "path": non-empty}}`; historical requires checkpoint, fresh requires null |
| `model_preset` | non-empty preset name |
| `model_config` | strict `ModelConfig.to_dict()` schema; unknown/missing fields rejected |
| `tokenizer_sha256` | 64-hex tokenizer manifest hash |
| `corpus_manifest_sha256` | 64-hex corpus manifest hash |
| `sft_selection` | `{"mode":"none"}` or explicit paths with per-file sha256/records, manifest_sha256 and total_records; `data/eval` and dev/test paths rejected |
| `sft_weight` | finite non-negative number; must be 0 for `sft_selection.mode=none` and positive for `explicit` |
| `splits` | distinct non-empty `train`, `dev`, `evaluation` identifiers |
| `random_seed` | non-negative integer |
| `device` | non-empty device name |
| `runtime_config` | JSON-safe object |
| `budget` | positive `max_steps`, `max_tokens`, finite positive `max_wall_clock_seconds` |
| `checkpoint_root` / `output_root` | non-empty paths |
| `stop_conditions` | non-empty list of strings |
| `rollback_reference` | non-empty string |
| `evaluation_protocol` | `id`, `metric_version: "utf8-target-bytes-v2"`, optional `sealed_set_sha256` (null or 64-hex) |
| `authorization` | `owner_reference` non-empty and `status` in `NOT_AUTHORIZED`, `PENDING`, `APPROVED`, `REVOKED`; status is a claim, never effective authorization |

Unknown top-level fields (including runtime observations/timestamps) are
rejected. `deterministic_dry_run(manifest)` emits a timestamp-free report with
`training_authorized=false`, `training_started=false`,
`runtime_observations=null`, `authorization_effective=false` and a canonical
manifest SHA-256. With no manifest argument the validator CLI uses a built-in
synthetic example.

## Manifest-to-entrypoint consistency

`validate_training_request_against_manifest(manifest, request)` compares source
commit, model preset/config, tokenizer/corpus hashes, starting checkpoint,
training split, SFT selection/weight, output roots and requested budget ceilings
against the immutable manifest. Even a consistent request reports
`authorization_effective=false`, `execution_blocked=true` and
`trusted_training_authorization_gate=UNAVAILABLE`; no caller-supplied
`APPROVED` claim enables training.
