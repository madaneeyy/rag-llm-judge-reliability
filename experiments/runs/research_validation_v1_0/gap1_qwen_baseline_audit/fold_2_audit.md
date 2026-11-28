# Qwen 3 8B baseline — independent audit, outer fold 2

**Status: PASS** — 54/54 checks passed; 271 records.

Records whose canonical question or sentence carried leading/trailing whitespace stripped by the runner: 119.

## Run sessions

| run_started_utc | records | first | last |
|---|---:|---|---|
| 2026-09-21T12:57:19.596777+00:00 | 271 | 2026-09-21T12:57:22.142305+00:00 | 2026-09-21T13:10:38.284846+00:00 |

## Checks

| id | check | passed / total | status |
|---|---|---:|---|
| A1 | JSONL SHA-256 equals the hash recorded by the outer-test evaluation manifest | 1 / 1 | PASS |
| B1 | every line is valid JSON | 271 / 271 | PASS |
| B2 | every record is record_type=baseline_judgment, status=success (no failure/event records exist) | 271 / 271 | PASS |
| B3 | no gold/router-label key anywhere in any record (recursive) | 271 / 271 | PASS |
| C:judge_id | judge_id == 'local_qwen3_8b' | 271 / 271 | PASS |
| C:provider | provider == 'ollama' | 271 / 271 | PASS |
| C:model | model == 'qwen3:8b' | 271 / 271 | PASS |
| C:model_id | model_id == '500a1f067a9f' | 271 / 271 | PASS |
| C:prompt_version | prompt_version == 'baseline-factuality-v1' | 271 / 271 | PASS |
| C:seed | seed == 42 | 271 / 271 | PASS |
| C:temperature | temperature == 0 | 271 / 271 | PASS |
| C:think | think == False | 271 / 271 | PASS |
| C:tools_enabled | tools_enabled == False | 271 / 271 | PASS |
| C:web_search_enabled | web_search_enabled == False | 271 / 271 | PASS |
| C:external_retrieval_enabled | external_retrieval_enabled == False | 271 / 271 | PASS |
| C:expected_api_cost_usd | expected_api_cost_usd == 0.0 | 271 / 271 | PASS |
| C:outer_fold | outer_fold == 2 | 271 / 271 | PASS |
| C:ollama_version | ollama_version == 0.34.2 where the field is present | 271 / 271 | PASS |
| D1 | identity field types (sentence_id int, query_id str, language str) | 271 / 271 | PASS |
| D2 | identity keys unique within fold | 271 / 271 | PASS |
| D3 | identity set equals the frozen split's fold membership | 1 / 1 | PASS |
| D4 | record count == 271 | 1 / 1 | PASS |
| E_question | input.question == canonical query (stripped) | 271 / 271 | PASS |
| E_candidate | input.candidate_sentence == canonical sentence (stripped) | 271 / 271 | PASS |
| E_context | input.context_texts == canonical context passages (exact) | 271 / 271 | PASS |
| F_formatter_agree | independent formatter == locked module's format_user_input | 271 / 271 | PASS |
| F_exact_prompt | exact_prompt rebuilt from canonical text + locked prompt source matches byte-for-byte | 271 / 271 | PASS |
| F_prompt_hash | full_request_text_sha256 == SHA-256(rebuilt exact_prompt) | 271 / 271 | PASS |
| F_ctx_hash | context_text_sha256 == SHA-256 of each canonical passage | 271 / 271 | PASS |
| G_body_duplicated | request_body_sha256 reproduced by payload [system=SYSTEM_INSTRUCTION, user=SYSTEM_INSTRUCTION+user_input] | 271 / 271 | PASS |
| G_spec_value | request_body_sha256_spec (where present) equals the documented spec | 271 / 271 | PASS |
| H_raw_model | raw_response.model == qwen3:8b | 271 / 271 | PASS |
| H_done | raw_response.done is true | 271 / 271 | PASS |
| H_role | raw message role == assistant | 271 / 271 | PASS |
| H_schema | raw message content is valid JSON matching the locked schema {verdict enum, non-empty rationale}, no extra keys | 271 / 271 | PASS |
| H_matches_stored | raw content verdict and rationale == stored verdict and rationale | 271 / 271 | PASS |
| H_stored_verdict_allowed | stored verdict in {Supported, Not Supported} | 271 / 271 | PASS |
| H_usage_consistent | stored usage counts == raw response counts | 271 / 271 | PASS |
| I_latency_positive | request latency > 0 | 271 / 271 | PASS |
| I_latency_ge_model_duration | client latency >= Ollama total_duration | 271 / 271 | PASS |
| K_attempts_1 | attempts_used == 1 | 271 / 271 | PASS |
| K_retry_errors_empty | retry_errors == [] | 271 / 271 | PASS |
| G_neg_control | negative control: single-delivery payload [user=user_input only] does NOT reproduce any recorded body hash | 271 / 271 | PASS |
| I1 | run_started_utc <= timestamp_utc | 271 / 271 | PASS |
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

- `outer_fold_2.jsonl`: `73e4c09ab404bc2da5836365da7348ae399911ef498765695f12736158ab4bac`
- `outer_fold_2_manifest.json`: `64b42703627eaec78d360b2f0edc08ec17ca059275bd8babda910a07be8a96ca`
- `outer_fold_2_environment.json`: `eb89a37b0ae145b6e1926c6e413356bb35c8c4567cdd7d853091f52b98d6fb36`
- `outer_fold_2_run.log`: `6ac5bea06df6865f1a71cb2c5a9dbdbb6a0ba29d342d4ddb4ae8a636fb813423`
