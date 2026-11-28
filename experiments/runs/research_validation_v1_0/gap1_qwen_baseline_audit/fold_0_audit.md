# Qwen 3 8B baseline — independent audit, outer fold 0

**Status: PASS** — 54/54 checks passed; 274 records.

Records whose canonical question or sentence carried leading/trailing whitespace stripped by the runner: 124.

## Run sessions

| run_started_utc | records | first | last |
|---|---:|---|---|
| 2026-09-21T11:11:31.188898+00:00 | 274 | 2026-09-21T11:11:37.618223+00:00 | 2026-09-21T11:25:07.567065+00:00 |

## Checks

| id | check | passed / total | status |
|---|---|---:|---|
| A1 | JSONL SHA-256 equals the hash recorded by the outer-test evaluation manifest | 1 / 1 | PASS |
| B1 | every line is valid JSON | 274 / 274 | PASS |
| B2 | every record is record_type=baseline_judgment, status=success (no failure/event records exist) | 274 / 274 | PASS |
| B3 | no gold/router-label key anywhere in any record (recursive) | 274 / 274 | PASS |
| C:judge_id | judge_id == 'local_qwen3_8b' | 274 / 274 | PASS |
| C:provider | provider == 'ollama' | 274 / 274 | PASS |
| C:model | model == 'qwen3:8b' | 274 / 274 | PASS |
| C:model_id | model_id == '500a1f067a9f' | 274 / 274 | PASS |
| C:prompt_version | prompt_version == 'baseline-factuality-v1' | 274 / 274 | PASS |
| C:seed | seed == 42 | 274 / 274 | PASS |
| C:temperature | temperature == 0 | 274 / 274 | PASS |
| C:think | think == False | 274 / 274 | PASS |
| C:tools_enabled | tools_enabled == False | 274 / 274 | PASS |
| C:web_search_enabled | web_search_enabled == False | 274 / 274 | PASS |
| C:external_retrieval_enabled | external_retrieval_enabled == False | 274 / 274 | PASS |
| C:expected_api_cost_usd | expected_api_cost_usd == 0.0 | 274 / 274 | PASS |
| C:outer_fold | outer_fold == 0 | 274 / 274 | PASS |
| C:ollama_version | ollama_version == 0.34.2 where the field is present | 0 / 0 | PASS |
| D1 | identity field types (sentence_id int, query_id str, language str) | 274 / 274 | PASS |
| D2 | identity keys unique within fold | 274 / 274 | PASS |
| D3 | identity set equals the frozen split's fold membership | 1 / 1 | PASS |
| D4 | record count == 274 | 1 / 1 | PASS |
| E_question | input.question == canonical query (stripped) | 274 / 274 | PASS |
| E_candidate | input.candidate_sentence == canonical sentence (stripped) | 274 / 274 | PASS |
| E_context | input.context_texts == canonical context passages (exact) | 274 / 274 | PASS |
| F_formatter_agree | independent formatter == locked module's format_user_input | 274 / 274 | PASS |
| F_exact_prompt | exact_prompt rebuilt from canonical text + locked prompt source matches byte-for-byte | 274 / 274 | PASS |
| F_prompt_hash | full_request_text_sha256 == SHA-256(rebuilt exact_prompt) | 274 / 274 | PASS |
| F_ctx_hash | context_text_sha256 == SHA-256 of each canonical passage | 274 / 274 | PASS |
| G_body_duplicated | request_body_sha256 reproduced by payload [system=SYSTEM_INSTRUCTION, user=SYSTEM_INSTRUCTION+user_input] | 274 / 274 | PASS |
| G_spec_value | request_body_sha256_spec (where present) equals the documented spec | 274 / 274 | PASS |
| H_raw_model | raw_response.model == qwen3:8b | 274 / 274 | PASS |
| H_done | raw_response.done is true | 274 / 274 | PASS |
| H_role | raw message role == assistant | 274 / 274 | PASS |
| H_schema | raw message content is valid JSON matching the locked schema {verdict enum, non-empty rationale}, no extra keys | 274 / 274 | PASS |
| H_matches_stored | raw content verdict and rationale == stored verdict and rationale | 274 / 274 | PASS |
| H_stored_verdict_allowed | stored verdict in {Supported, Not Supported} | 274 / 274 | PASS |
| H_usage_consistent | stored usage counts == raw response counts | 274 / 274 | PASS |
| I_latency_positive | request latency > 0 | 274 / 274 | PASS |
| I_latency_ge_model_duration | client latency >= Ollama total_duration | 274 / 274 | PASS |
| K_attempts_1 | attempts_used == 1 | 274 / 274 | PASS |
| K_retry_errors_empty | retry_errors == [] | 274 / 274 | PASS |
| G_neg_control | negative control: single-delivery payload [user=user_input only] does NOT reproduce any recorded body hash | 274 / 274 | PASS |
| I1 | run_started_utc <= timestamp_utc | 274 / 274 | PASS |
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

- `outer_fold_0.jsonl`: `178d25424e8a0ba766183f853ccdc6d4e607ee2b8a39ab9a5b3a11efd51b22e4`
- `outer_fold_0_manifest.json`: `bb9ce8db08d26ec9ec34fcb248d31bde43c321c1a9a2982478f6e4f515d6e409`
- `outer_fold_0_environment.json`: `a19ce24195b805fb24ed5b57a881c64ffadd5d8264a795f9e5428e2fed8ef921`
- `outer_fold_0_run.log`: `27fb599c9a99bedd855ff6b8cef732789dc4a4782fc24d3f7cdd6e852a000092`
