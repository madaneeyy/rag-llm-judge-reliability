# Qwen 3 8B baseline — independent audit, outer fold 1

**Status: PASS** — 54/54 checks passed; 277 records.

Records whose canonical question or sentence carried leading/trailing whitespace stripped by the runner: 126.

## Run sessions

| run_started_utc | records | first | last |
|---|---:|---|---|
| 2026-09-21T11:52:03.556519+00:00 | 277 | 2026-09-21T11:52:05.878575+00:00 | 2026-09-21T12:05:30.532307+00:00 |

## Checks

| id | check | passed / total | status |
|---|---|---:|---|
| A1 | JSONL SHA-256 equals the hash recorded by the outer-test evaluation manifest | 1 / 1 | PASS |
| B1 | every line is valid JSON | 277 / 277 | PASS |
| B2 | every record is record_type=baseline_judgment, status=success (no failure/event records exist) | 277 / 277 | PASS |
| B3 | no gold/router-label key anywhere in any record (recursive) | 277 / 277 | PASS |
| C:judge_id | judge_id == 'local_qwen3_8b' | 277 / 277 | PASS |
| C:provider | provider == 'ollama' | 277 / 277 | PASS |
| C:model | model == 'qwen3:8b' | 277 / 277 | PASS |
| C:model_id | model_id == '500a1f067a9f' | 277 / 277 | PASS |
| C:prompt_version | prompt_version == 'baseline-factuality-v1' | 277 / 277 | PASS |
| C:seed | seed == 42 | 277 / 277 | PASS |
| C:temperature | temperature == 0 | 277 / 277 | PASS |
| C:think | think == False | 277 / 277 | PASS |
| C:tools_enabled | tools_enabled == False | 277 / 277 | PASS |
| C:web_search_enabled | web_search_enabled == False | 277 / 277 | PASS |
| C:external_retrieval_enabled | external_retrieval_enabled == False | 277 / 277 | PASS |
| C:expected_api_cost_usd | expected_api_cost_usd == 0.0 | 277 / 277 | PASS |
| C:outer_fold | outer_fold == 1 | 277 / 277 | PASS |
| C:ollama_version | ollama_version == 0.34.2 where the field is present | 277 / 277 | PASS |
| D1 | identity field types (sentence_id int, query_id str, language str) | 277 / 277 | PASS |
| D2 | identity keys unique within fold | 277 / 277 | PASS |
| D3 | identity set equals the frozen split's fold membership | 1 / 1 | PASS |
| D4 | record count == 277 | 1 / 1 | PASS |
| E_question | input.question == canonical query (stripped) | 277 / 277 | PASS |
| E_candidate | input.candidate_sentence == canonical sentence (stripped) | 277 / 277 | PASS |
| E_context | input.context_texts == canonical context passages (exact) | 277 / 277 | PASS |
| F_formatter_agree | independent formatter == locked module's format_user_input | 277 / 277 | PASS |
| F_exact_prompt | exact_prompt rebuilt from canonical text + locked prompt source matches byte-for-byte | 277 / 277 | PASS |
| F_prompt_hash | full_request_text_sha256 == SHA-256(rebuilt exact_prompt) | 277 / 277 | PASS |
| F_ctx_hash | context_text_sha256 == SHA-256 of each canonical passage | 277 / 277 | PASS |
| G_body_duplicated | request_body_sha256 reproduced by payload [system=SYSTEM_INSTRUCTION, user=SYSTEM_INSTRUCTION+user_input] | 277 / 277 | PASS |
| G_spec_value | request_body_sha256_spec (where present) equals the documented spec | 277 / 277 | PASS |
| H_raw_model | raw_response.model == qwen3:8b | 277 / 277 | PASS |
| H_done | raw_response.done is true | 277 / 277 | PASS |
| H_role | raw message role == assistant | 277 / 277 | PASS |
| H_schema | raw message content is valid JSON matching the locked schema {verdict enum, non-empty rationale}, no extra keys | 277 / 277 | PASS |
| H_matches_stored | raw content verdict and rationale == stored verdict and rationale | 277 / 277 | PASS |
| H_stored_verdict_allowed | stored verdict in {Supported, Not Supported} | 277 / 277 | PASS |
| H_usage_consistent | stored usage counts == raw response counts | 277 / 277 | PASS |
| I_latency_positive | request latency > 0 | 277 / 277 | PASS |
| I_latency_ge_model_duration | client latency >= Ollama total_duration | 277 / 277 | PASS |
| K_attempts_1 | attempts_used == 1 | 277 / 277 | PASS |
| K_retry_errors_empty | retry_errors == [] | 277 / 277 | PASS |
| G_neg_control | negative control: single-delivery payload [user=user_input only] does NOT reproduce any recorded body hash | 277 / 277 | PASS |
| I1 | run_started_utc <= timestamp_utc | 277 / 277 | PASS |
| I2 | timestamps non-decreasing in file order within each run session | 1 / 1 | PASS |
| J1 | manifest status PASS, 0 failures, 0 remaining, unique total == rows | 1 / 1 | PASS |
| J2 | manifest gold flags false and model identity matches | 1 / 1 | PASS |
| J3 | environment: model/prompt/seed/temperature/think match; canonical and split hashes equal locked values | 1 / 1 | PASS |
| J4 | environment gold flags False where present; if absent, embargo affirmed by manifest and run log | 1 / 1 | PASS |
| J5 | log: zero failure records added and zero remaining at end | 1 / 1 | PASS |
| J6 | log: every session states 'Gold-label columns loaded: NONE' | 1 / 1 | PASS |
| J7 | log/manifest/records agree: rows - already_completed_at_last_session == successful_records_added | 1 / 1 | PASS |
| J8 | number of distinct record sessions == number of log sessions | 1 / 1 | PASS |
| Z1 | historical files byte-identical before and after this audit | 1 / 1 | PASS |

## File hashes (SHA-256, unchanged by this audit)

- `outer_fold_1.jsonl`: `2fd8984b0db85685ffcd07039dc283a3e45c438775b7bc913a64c8b3c884ecc2`
- `outer_fold_1_manifest.json`: `318962d646403337af7c5faa6c5bb6122c5795b42d3254fab5d12249ca979eb2`
- `outer_fold_1_environment.json`: `5772ee9a22f083956f8af4045c73983d86224777214d06b0b5cdccc8a4ef0f49`
- `outer_fold_1_run.log`: `1cb018427affd7d971fec9ac33cf9f7cd39901164ca83d64cb9492899b4d5a59`
