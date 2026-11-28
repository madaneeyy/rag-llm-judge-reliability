# Qwen 3 8B baseline — independent audit, outer fold 3

**Status: PASS** — 54/54 checks passed; 261 records.

Records whose canonical question or sentence carried leading/trailing whitespace stripped by the runner: 110.

## Run sessions

| run_started_utc | records | first | last |
|---|---:|---|---|
| 2026-09-21T13:16:49.040572+00:00 | 261 | 2026-09-21T13:16:52.607121+00:00 | 2026-09-21T13:29:59.987910+00:00 |

## Checks

| id | check | passed / total | status |
|---|---|---:|---|
| A1 | JSONL SHA-256 equals the hash recorded by the outer-test evaluation manifest | 1 / 1 | PASS |
| B1 | every line is valid JSON | 261 / 261 | PASS |
| B2 | every record is record_type=baseline_judgment, status=success (no failure/event records exist) | 261 / 261 | PASS |
| B3 | no gold/router-label key anywhere in any record (recursive) | 261 / 261 | PASS |
| C:judge_id | judge_id == 'local_qwen3_8b' | 261 / 261 | PASS |
| C:provider | provider == 'ollama' | 261 / 261 | PASS |
| C:model | model == 'qwen3:8b' | 261 / 261 | PASS |
| C:model_id | model_id == '500a1f067a9f' | 261 / 261 | PASS |
| C:prompt_version | prompt_version == 'baseline-factuality-v1' | 261 / 261 | PASS |
| C:seed | seed == 42 | 261 / 261 | PASS |
| C:temperature | temperature == 0 | 261 / 261 | PASS |
| C:think | think == False | 261 / 261 | PASS |
| C:tools_enabled | tools_enabled == False | 261 / 261 | PASS |
| C:web_search_enabled | web_search_enabled == False | 261 / 261 | PASS |
| C:external_retrieval_enabled | external_retrieval_enabled == False | 261 / 261 | PASS |
| C:expected_api_cost_usd | expected_api_cost_usd == 0.0 | 261 / 261 | PASS |
| C:outer_fold | outer_fold == 3 | 261 / 261 | PASS |
| C:ollama_version | ollama_version == 0.34.2 where the field is present | 261 / 261 | PASS |
| D1 | identity field types (sentence_id int, query_id str, language str) | 261 / 261 | PASS |
| D2 | identity keys unique within fold | 261 / 261 | PASS |
| D3 | identity set equals the frozen split's fold membership | 1 / 1 | PASS |
| D4 | record count == 261 | 1 / 1 | PASS |
| E_question | input.question == canonical query (stripped) | 261 / 261 | PASS |
| E_candidate | input.candidate_sentence == canonical sentence (stripped) | 261 / 261 | PASS |
| E_context | input.context_texts == canonical context passages (exact) | 261 / 261 | PASS |
| F_formatter_agree | independent formatter == locked module's format_user_input | 261 / 261 | PASS |
| F_exact_prompt | exact_prompt rebuilt from canonical text + locked prompt source matches byte-for-byte | 261 / 261 | PASS |
| F_prompt_hash | full_request_text_sha256 == SHA-256(rebuilt exact_prompt) | 261 / 261 | PASS |
| F_ctx_hash | context_text_sha256 == SHA-256 of each canonical passage | 261 / 261 | PASS |
| G_body_duplicated | request_body_sha256 reproduced by payload [system=SYSTEM_INSTRUCTION, user=SYSTEM_INSTRUCTION+user_input] | 261 / 261 | PASS |
| G_spec_value | request_body_sha256_spec (where present) equals the documented spec | 261 / 261 | PASS |
| H_raw_model | raw_response.model == qwen3:8b | 261 / 261 | PASS |
| H_done | raw_response.done is true | 261 / 261 | PASS |
| H_role | raw message role == assistant | 261 / 261 | PASS |
| H_schema | raw message content is valid JSON matching the locked schema {verdict enum, non-empty rationale}, no extra keys | 261 / 261 | PASS |
| H_matches_stored | raw content verdict and rationale == stored verdict and rationale | 261 / 261 | PASS |
| H_stored_verdict_allowed | stored verdict in {Supported, Not Supported} | 261 / 261 | PASS |
| H_usage_consistent | stored usage counts == raw response counts | 261 / 261 | PASS |
| I_latency_positive | request latency > 0 | 261 / 261 | PASS |
| I_latency_ge_model_duration | client latency >= Ollama total_duration | 261 / 261 | PASS |
| K_attempts_1 | attempts_used == 1 | 261 / 261 | PASS |
| K_retry_errors_empty | retry_errors == [] | 261 / 261 | PASS |
| G_neg_control | negative control: single-delivery payload [user=user_input only] does NOT reproduce any recorded body hash | 261 / 261 | PASS |
| I1 | run_started_utc <= timestamp_utc | 261 / 261 | PASS |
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

- `outer_fold_3.jsonl`: `395a16ac3b1aabc7a3840134dac47d145c3bed89e3cc9dc3efa43a7b3fac6bb4`
- `outer_fold_3_manifest.json`: `f808010187fcf8c2494f2c7e47af8a0f3cdd70532ca4c62ad164fb5170dfc92f`
- `outer_fold_3_environment.json`: `4231bce7ffae4c742eb5948ce43f2bc0a2831c9121088d7cec88d0c8ac5dca79`
- `outer_fold_3_run.log`: `e47e4e8767385858764f564bafa029f703ae91fa6c64601f8f2b84e51dea5f2a`
