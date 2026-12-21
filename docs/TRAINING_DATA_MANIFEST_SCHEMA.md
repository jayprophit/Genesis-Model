# `genesis-training-data-manifest/v1`

Implemented by pure-stdlib `genesis_model/data_provenance.py`. This manifest is
required for `training_mode="g2"` base data and is validated before any output
directory is created or training step executes.

Required fields:

| Field | Rule |
|---|---|
| `schema` | `genesis-training-data-manifest/v1` |
| `split_id` | non-empty declared training split identity; dev/test/eval/evaluation/validation names rejected |
| `split_role` | exactly `train` |
| `tokenizer_sha256` | 64-hex SHA-256 of the explicit tokenizer file |
| `source_mode` | `raw_corpus` or `shard` |
| `sources` | non-empty list of exact `{path, sha256, bytes}` entries; files must exist and match actual SHA-256/byte size; `data/eval/*` paths rejected |
| `synthetic_components` | list; only `synthetic_vision_captions` allowed and must be explicitly declared when used |
| `evaluation_hashes` | list of 64-hex evaluation content hashes; overlapping any source hash is refused |
| `excluded_files` | optional list of held-out paths; any overlap with sources is refused |

For `shard` mode an exact `shard` object is required:
`{sha256, corpus_digest, token_count}` and must match the actual shard file
(standard SHA-256, `corpus_digest([shard])`, and `size // 4` token count). For
`raw_corpus` mode `corpus_paths` must exactly match the manifest sources and no
`shard` field is allowed. An explicit valid tokenizer file is required in both
modes. `training_mode="fixture"` retains legacy test-only `DEFAULT_CORPUS`,
bundled seed and synthetic captions under an explicit non-G2 label
(`g2_evidence=false`); it is never accepted as genuine G2 training evidence.
