# `genesis-inference-evidence/v1` (hash consistency only)

Implemented by `genesis_model/inference_evidence.py` (pure stdlib).

A record binds:

- `evidence_id`, `evidence_version` (`1`), `schema`
- exact `checkpoint_sha256`, `tokenizer_sha256`, `evaluation_set_sha256`
- `case_id`, `output_source` (allowed values only; always caller-claimed)
- `output_sha256`
- optional safe relative `artifact_path` (absolute paths, drive letters, `.`/`..` segments, NUL and empty segments rejected)
- `decoding` (`temperature`, `top_k`, `top_p`, `max_new_tokens`, `seed`)
- `runtime_claim` (`device`, `steps_executed`, `started_at`, `completed_at`, `timed_out`, `duration_seconds`)

Validation compares the record's hashes against caller-supplied expected
checkpoint/tokenizer/evaluation/case/output identities and distinguishes
**hash consistency** from authentication. No trusted inference producer or
verifier mechanism is implemented here. Therefore every validation report
reports:

- `authentication_status = "AUTHENTICATION_UNAVAILABLE"`
- `authenticated = false`
- `independently_verified = false`
- `release_grade = false`
- `runtime_claims_verified = false`
- `tool_execution_observed = false`

Unknown/forged fields such as `authenticated`, `signature`, `release_grade` or
reviewer role claims are rejected by the strict schema. Existing
synthetic/recorded-output evaluator semantics in `genesis_model/tool_eval.py`
are preserved and remain separate from this evidence contract.
