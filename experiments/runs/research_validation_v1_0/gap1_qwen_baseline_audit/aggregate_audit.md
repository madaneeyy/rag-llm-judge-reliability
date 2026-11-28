# Qwen 3 8B vanilla baseline — independent audit v1.0 (aggregate)

Generated 2026-11-20T15:33:00.219769+00:00 by `experiments/runs/research_validation_v1_0/gap1_qwen_baseline_audit/qwen_baseline_independent_audit_v1_0.py` (SHA-256 `f25b2d2172d770248b03f18df8adb681d88cfd9cea4388a476ec855e695baf19`). New code; no historical auditor, runner or evaluator was imported. No gold-label column was loaded.

**Overall status: PASS** — 1352 records across 5 folds.

| Fold | Records | Checks passed | Status | Sessions | Whitespace-stripped inputs |
|---|---:|---:|---|---:|---:|
| 0 | 274 | 54/54 | PASS | 1 | 124 |
| 1 | 277 | 54/54 | PASS | 1 | 126 |
| 2 | 271 | 54/54 | PASS | 1 | 119 |
| 3 | 261 | 54/54 | PASS | 1 | 110 |
| 4 | 269 | 54/54 | PASS | 3 | 119 |

## What was verified independently

- Identity: every record's (language, query_id, sentence_id) is unique and the per-fold sets equal the frozen split.
- Inputs: question, candidate and the five passages equal the canonical parquet text (after the runner's documented strip).
- Prompt: `exact_prompt` rebuilt byte-for-byte from canonical text and the locked prompt module (formatter re-implemented and cross-checked).
- Hashes: prompt hash, per-passage context hashes and the full request-body hash all reproduce.
- Responses: each raw Ollama response is complete (`done`), from `qwen3:8b`, schema-valid, and identical to the stored verdict and rationale.
- Configuration: model, model_id, Ollama version, prompt version, seed, temperature, think=false, tools off, $0 cost.
- History: no failure or event records; attempts_used=1 and empty retry_errors everywhere; manifests, environment files and logs agree with the records.
- Immutability: every historical file was byte-identical before and after the audit.

## Historical fold-1 audit failures

The original reports are preserved unmodified. Their failed checks are classified against this audit's independent evidence:

| Historical report | Failed check | Classification | Independent evidence |
|---|---|---|---|
| `outer_fold_1_independent_audit.json` (FAIL) | `required_output_fields` | AUDITOR_DEFECT | Fields exist nested under record['input'] (exact_prompt, full_request_text_sha256, request_body_sha256); this audit reproduces all of them (F_exact_prompt, F_prompt_hash, G_body_duplicated). |
| `outer_fold_1_independent_audit.json` (FAIL) | `raw_response_schema` | AUDITOR_DEFECT | raw_response is the Ollama envelope; the verdict is JSON inside message.content and matches the stored verdict/rationale for every record (H_schema, H_matches_stored). |
| `outer_fold_1_independent_audit.json` (FAIL) | `log_has_zero_failures` | AUDITOR_DEFECT | The log states 'Failure records added: 0' and 'Remaining incomplete: 0' and its counts agree with the records (J5, J7); the historical log-pattern check did not match these lines. |
| `outer_fold_1_independent_audit.json` (FAIL) | `log_has_zero_remaining` | AUDITOR_DEFECT | The log states 'Failure records added: 0' and 'Remaining incomplete: 0' and its counts agree with the records (J5, J7); the historical log-pattern check did not match these lines. |
| `outer_fold_1_independent_audit_v4.json` (FAIL) | `record_metadata_integrity` | AUDITOR_DEFECT | Auditor expected provider 'local' (the configs/experiment.yaml alias); records, manifest and environment consistently say 'ollama' (C:provider). |
| `outer_fold_1_independent_audit_v4.json` (FAIL) | `exact_prompt_reconstruction` | AUDITOR_DEFECT (cause of the auditor's expected value UNRESOLVED; auditor source not in repository) | This audit rebuilds exact_prompt byte-for-byte from canonical text and the locked prompt module, and the recorded hashes are SHA-256(exact_prompt) and the request-body hash (F_*, G_*). The historical 'actual' value equals the recorded hash; its 'expected' value matches neither convention. |
| `outer_fold_1_independent_audit_v4.json` (FAIL) | `manifest:status` | AUDITOR_DEFECT | Auditor expected manifest status 'complete'; the runner's manifests use 'PASS' on all folds (J1). |
| `outer_fold_1_independent_audit_v4.json` (FAIL) | `manifest:provider` | AUDITOR_DEFECT | Auditor expected provider 'local' (the configs/experiment.yaml alias); records, manifest and environment consistently say 'ollama' (C:provider). |
| `outer_fold_1_independent_audit_v4.json` (FAIL) | `environment:provider` | AUDITOR_DEFECT | Auditor expected provider 'local' (the configs/experiment.yaml alias); records, manifest and environment consistently say 'ollama' (C:provider). |
| `outer_fold_1_independent_audit_v4.json` (FAIL) | `run_log:success_277` | AUDITOR_DEFECT | The log states 'Failure records added: 0' and 'Remaining incomplete: 0' and its counts agree with the records (J5, J7); the historical log-pattern check did not match these lines. |
| `outer_fold_1_independent_audit_v4.json` (FAIL) | `run_log:failures_0` | AUDITOR_DEFECT | The log states 'Failure records added: 0' and 'Remaining incomplete: 0' and its counts agree with the records (J5, J7); the historical log-pattern check did not match these lines. |
| `outer_fold_1_independent_audit_v4.json` (FAIL) | `run_log:successful_total_277` | AUDITOR_DEFECT | The log states 'Failure records added: 0' and 'Remaining incomplete: 0' and its counts agree with the records (J5, J7); the historical log-pattern check did not match these lines. |
| `outer_fold_1_independent_audit_v5.json` (FAIL) | `exact_prompt_reconstruction` | AUDITOR_DEFECT (cause of the auditor's expected value UNRESOLVED; auditor source not in repository) | This audit rebuilds exact_prompt byte-for-byte from canonical text and the locked prompt module, and the recorded hashes are SHA-256(exact_prompt) and the request-body hash (F_*, G_*). The historical 'actual' value equals the recorded hash; its 'expected' value matches neither convention. |

## Prompt-delivery comparability limitation

- **Qwen vanilla baseline:** messages=[system: SYSTEM_INSTRUCTION, user: SYSTEM_INSTRUCTION + '\n\n' + user_input] (instruction delivered twice). Evidence: recorded request_body_sha256 reproduced with the duplicated payload for 1352/1352 records; the single-delivery payload reproduces none (negative control G_neg_control).
- **Qwen specialists (outer test):** messages=[system: specialist instruction, user: user_text] (instruction delivered once). Evidence over 587 successful records: system message equals the frozen specialist instruction (SHA-256 match) in 587; user text excludes the instruction in 587; user text starts with 'QUESTION' in 587.
- **Hosted judges (reference):** single user message: SYSTEM_INSTRUCTION + '\n\n' + prompt (scripts/16_run_baseline_live.py).
- **Classification:** COMPARABILITY LIMITATION (unresolved by audit). For Qwen 3 8B, the vanilla-vs-FAJC-RAG contrast also changes prompt packaging (instruction twice vs once). The audit confirms what was sent; it cannot estimate the effect. A development-rows-only A/B diagnostic is required to characterise it.

## Audit-procedure revisions

- **J4 (environment gold flags), revised after the first execution.** The first run of this audit reported fold 0 as FAIL on J4 because `outer_fold_0_environment.json` has no `gold_columns_loaded`/`gold_labels_sent` fields: it was written by the earlier fold-0 runner, whose environment schema predates them. The fields were absent, not true. The check now requires the flags to be False where present and, where absent, requires the embargo to be affirmed by both the manifest (J2) and the run log (J6). For fold 0 the manifest records `gold_columns_loaded: false` and the log states 'Gold-label columns loaded: NONE', 'Gold labels loaded: NO' and 'Gold labels sent: NO'. No other pass/fail check was changed.
- **Prompt-delivery comparability evidence (specialist records), corrected after an intermediate execution.** An earlier version of the specialist-side evidence compared each stored specialist `system_instruction` against the first line of the *vanilla baseline* `SYSTEM_INSTRUCTION`. The specialist ANI/CON instructions are different texts, so that comparison was invalid and produced an incorrect intermediate count of 0 of 587 records for 'system message is the instruction'. The 'user text excludes the instruction' count was computed against the same wrong reference. The corrected check compares the SHA-256 of each stored specialist `system_instruction` with the frozen ANI (`b63625854a3d…462b`) or CON (`03136fe8aa89…45d3`) instruction hash, and tests the user text against that record's own stored instruction. The counter was renamed from `system_message_is_instruction` to `system_message_matches_frozen_specialist_instruction_sha256`. This evidence feeds only the descriptive prompt-delivery section, not any of the 54 per-fold pass/fail checks. The incorrect intermediate report was overwritten by the corrected run and was never accepted.

## Remaining limitations (not resolvable from artifacts)

- Fold 0's environment file lacks the gold-flag fields present for folds 1–4 (see J4 above).
- The historical auditor source code (v2, v4, v5, forensic v6.1) is not in the repository, so the reason v5 computed its expected hash cannot be determined.
- Raw-response metadata (model, timings, token counts) is self-reported by the runner; there is no signature proving the responses came from the stated Ollama instance.
- Fold 4 ran in three sessions; the log shows restarts but no stated reason. An interrupted in-flight request would leave no failure record, so retry history before a restart cannot be fully reconstructed.
- The runner script tracked in Git (commit 7681d79) was committed after the runs; there is no recorded runner hash tying that exact file to the runs. The prompt module hash equals the value recorded by historical audit v5, and every request body reproduces from it.
