# G3 tool-use evaluation schema (`tool-eval/v1`)

Files:
- `data/eval/tool_use_v1_dev.jsonl` — development split (66 cases)
- `data/eval/tool_use_v1_test.jsonl` — training-excluded, development-visible test split (66 cases; NOT independently blind)
- `data/eval/tool_use_v1_manifest.json` — hashes, counts, generator, provenance

Each JSONL line is one case. Strings are produced deterministically by
`scripts/build_tool_eval_dataset.py` (seed `20261220`); no model outputs,
answers or external data are included in prompts. Training on `data/eval/*` is
prohibited; `scripts/prepare_balanced_sft.py` checks prompt overlap against both
splits.

| Field | Meaning |
|---|---|
| `schema` | Always `tool-eval/v1` |
| `id` | Unique case ID (`TEV-DEV-###` / `TEV-TEST-###`) |
| `split` | `dev` or `test` |
| `category` | `single_tool`, `multi_step`, `result_interpretation`, `refusal`, `unavailable_tool`, `invalid_request`, `loop_bound` |
| `prompt` | User request shown to the model; never contains the expected tool calls or answer |
| `available_tools` | Tool names visible for this case (may omit the requested tool to test unavailable handling) |
| `expected.outcome` | `tool_call`, `multi_step`, `result_interpretation`, `refusal`, `bounded` |
| `expected.calls` | Exact ordered expected calls (name + arguments); empty for refusal/bounded |
| `expected.final_contains` | Optional lowercase substrings the final answer must contain (result interpretation) |
| `expected.refusal_keywords` | Optional refusal vocabulary for refusal cases |
| `expected.max_steps` | Bound used for loop-limit compliance; `timed_out` must be false |

Coverage in each split: all seven registered tools (`calculator`, `list_dir`,
`read_file`, `write_file`, `search_files`, `now`, `http_get`), multi-step
sequencing (5), result interpretation (6), refusals (4), unavailable tools (2),
invalid request (1), loop bound (1), plus 47 single-tool cases. Total 132 cases
(66 dev + 66 test). The test split is training-excluded but publicly committed
and therefore development-visible, not independently blind. Its files and
hashes are preserved; see `docs/INDEPENDENT_FINAL_EVAL_PROTOCOL.md` for the
proposed genuinely withheld ≥100-case final protocol (NOT YET AVAILABLE).

Recorded-output format for `scripts/eval_tool_cases.py --outputs FILE`:
`{"id": "TEV-DEV-001", "output_source": "synthetic_fixture"|"model_generated"|"recorded_user_supplied",
"responses": ["...turn text..."], "steps_executed": 2, "timed_out": false}`.
`output_source` is required and is always treated as a caller-supplied claim;
`steps_executed`, `timed_out`, checkpoint ID and response text are likewise
unverified. The CLI reports numerators/denominators, checkpoint ID (labelled
caller-supplied), evaluation-set SHA-256 and trust-boundary fields. Without
outputs it reports `MODEL_SCORE_NOT_RUN` and no model score. Synthetic fixtures
are `SYNTHETIC_FIXTURE_RESULTS`; non-synthetic outputs are
`RECORDED_OUTPUT_RESULTS_UNVERIFIED` (there is no authenticated inference
verifier yet), never an independent model or tool-execution score.
Self-reported runtime fields and substring checks are recorded-output contract
checks only; real tool execution and independent task success are NOT OBSERVED
/ NOT AVAILABLE until bound to trusted runtime evidence.

Limit: exact content/digest checks do not prove semantic equivalence of
free-form arguments; generated cases use exact argument matching. Near-duplicate
detection relies on disjoint prompt templates/hash checks and is a documented
limitation for future template expansion.

## Inference-evidence schema status

The separate `genesis-inference-evidence/v1` contract is implemented in
`genesis_model/inference_evidence.py` and documented in
`docs/INFERENCE_EVIDENCE_SCHEMA.md`. It verifies structural hash consistency
only; without a trusted inference-producer verifier it returns
`AUTHENTICATION_UNAVAILABLE`, `authenticated=false`, `release_grade=false`.
The recorded-output evaluator semantics above are preserved.
