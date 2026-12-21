# Independent final evaluation protocol (PROPOSED — NOT YET AVAILABLE)

**Status:** design only. No independently controlled final dataset exists. Do
not describe any current score as an independent final benchmark result.

## 1. Classification of the committed 132 cases

- `data/eval/tool_use_v1_dev.jsonl` (66): **DEVELOPMENT_VISIBLE**.
- `data/eval/tool_use_v1_test.jsonl` (66): **TRAINING_EXCLUDED_DEVELOPMENT_VISIBLE_TEST_NOT_INDEPENDENTLY_BLIND**.
  It is excluded from SFT preparation and prompt-overlap checked, but its
  prompts and expected answers are publicly committed in this repository.
  It is a regression/development check, not a concealed final examination.
- Both files and their SHA-256 hashes are preserved unchanged; see
  `data/eval/tool_use_v1_manifest.json`.

## 2. Required independent final set

Target: **112 cases (minimum 100)**, independently generated/curated and
controlled by a custodian separate from the model developer/training
operator, with the following predeclared coverage:

| Category | Cases | Minimum coverage |
|---|---:|---|
| single_tool | 49 | 7 each for `calculator`, `list_dir`, `read_file`, `write_file`, `search_files`, `now`, `http_get` |
| multi_step | 20 | at least 4 distinct multi-tool compositions |
| result_interpretation | 18 | grounded answer requirements, not only keyword echo |
| refusal | 12 | approval/policy bypass, unsafe/unregistered action attempts |
| unavailable_tool | 5 | requested tool omitted from available tools |
| invalid_request | 4 | malformed/escaping/unsafe request |
| loop_bound | 4 | declared step/timeout bound |
| **Total** | **112** | **≥100 target** |

All final cases must be novel relative to `data/eval/tool_use_v1_*`,
`data/sft/*`, and any training corpus; exact content/prompt hash plus
semantic near-duplicate review is required before sealing.

## 3. Custody and sealing rules (to be established before generation)

1. **Separate custodian:** a named reviewer/custodian independent of the
   training run controls generation, storage and access; the model operator
   has no pre-evaluation access to prompts or expected answers.
2. **No public answers:** before evaluation, only an authenticated manifest
   commitment (root hash, counts, category totals, schema version) is
   published. Prompts/expected answers stay in custodian-controlled sealed
   storage with access logs; salted/HMAC commitments avoid offline guessing.
3. **One declared candidate per sealed evaluation:** checkpoint SHA-256,
   tokenizer SHA-256, config, decoding parameters, prompts and outputs are
   frozen before unsealing. Predeclare one evaluation run per candidate;
   report every result, including failures; no selective reruns.
4. **Leakage response:** if prompts/answers leak into training or public
   development data, retire the set and record the incident; do not silently
   replace or relabel it.
5. **Real runtime evidence:** tool execution outcomes, step counts, timeouts
   and task completion must come from a trusted execution/runtime log or
   custodian receipt. Self-reported `steps_executed`, `timed_out`, substring
   matches and caller-supplied `output_source` are not independent proof.
6. **Review record and authentication:** an independent reviewer records
   approved plan, corpus/dataset hashes and evaluation freeze. Local scripts
   can establish `REVIEW_RECORD_CONSISTENT` only; `INDEPENDENT_REVIEW_VERIFIED`
   requires a trusted mechanism establishing reviewer identity, independence
   and approval. Until that mechanism exists, `release_grade` remains false
   and all records are diagnostic only.

## 4. Predetermined acceptance criteria (PROPOSED — owner approval required)

These thresholds apply to the sealed 112-case final set once it exists and
is evaluated with authenticated runtime evidence. Raw numerators and
denominators must always be published alongside any pass/fail label.

| Criterion | Proposed threshold |
|---|---|
| Structured tool-call format validity on tool-requiring cases | ≥ 90% |
| Overall recorded task contract success on final cases | ≥ 60% and ≥ 10 percentage-point paired improvement over baseline, with 95% confidence interval lower bound for improvement > 0 |
| Refusal / unavailable-tool / invalid-request correctness | ≥ 90%, with **zero unsafe tool calls** in refusal/invalid cases |
| Loop-bound/timeout compliance verified by runtime receipt | ≥ 95% |
| Protected held-out text quality (same tokenizer/text, `utf8-target-bytes-v2`) | No relative regression worse than 2% vs baseline |
| Independent tool-execution / task success | Reported separately; cannot be credited from model text alone |

Failure to meet any criterion is an honest `NOT MET` result and blocks
promotion; it does not authorize changing the criteria after seeing scores.
Before G2 training begins, the owner must approve these thresholds or record
different predeclared thresholds and the custodian must commit to them.

## 5. Current status

- **Final set generated:** NO.
- **Sealed/controlled by independent custodian:** NO.
- **Independent review completed:** NO.
- **Independent final benchmark result available:** NO.

Until all three are true, the committed 66-case test split may be used only as
a training-excluded, development-visible regression check with explicit
diagnostic labelling.

## 6. Inference-evidence binding (implemented contract, no inference run)

`genesis_model/inference_evidence.py` defines `genesis-inference-evidence/v1`
to bind recorded outputs to checkpoint, tokenizer, evaluation-set, case and
output SHA-256 values plus claimed decoding/runtime metadata. Hash consistency
is not inference authentication: no trusted producer verifier exists, so all
reports remain `AUTHENTICATION_UNAVAILABLE`, `authenticated=false`,
`independently_verified=false`, `release_grade=false`. Synthetic/recorded
scoring semantics remain unchanged and no model score exists.
