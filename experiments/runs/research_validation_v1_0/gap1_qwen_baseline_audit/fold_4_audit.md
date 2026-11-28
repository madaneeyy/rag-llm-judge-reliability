# Qwen 3 8B baseline — independent audit, outer fold 4

**Status: PASS** — 54/54 checks passed; 269 records.

Records whose canonical question or sentence carried leading/trailing whitespace stripped by the runner: 119.

## Run sessions

| run_started_utc | records | first | last |
|---|---:|---|---|
| 2026-09-21T15:41:34.832916+00:00 | 3 | 2026-09-21T15:41:39.194687+00:00 | 2026-09-21T15:41:44.875984+00:00 |
| 2026-09-21T15:41:51.300039+00:00 | 47 | 2026-09-21T15:41:53.950428+00:00 | 2026-09-21T15:44:52.770016+00:00 |
| 2026-09-21T15:45:10.298806+00:00 | 219 | 2026-09-21T15:45:12.688314+00:00 | 2026-09-21T15:59:16.157971+00:00 |

## Checks

| id | check | passed / total | status |
|---|---|---:|---|
| A1 | JSONL SHA-256 equals the hash recorded by the outer-test evaluation manifest | 1 / 1 | PASS |
| B1 | every line is valid JSON | 269 / 269 | PASS |
| B2 | every record is record_type=baseline_judgment, status=success (no failure/event records exist) | 269 / 269 | PASS |
| B3 | no gold/router-label key anywhere in any record (recursive) | 269 / 269 | PASS |
| C:judge_id | judge_id == 'local_qwen3_8b' | 269 / 269 | PASS |
| C:provider | provider == 'ollama' | 269 / 269 | PASS |
| C:model | model == 'qwen3:8b' | 269 / 269 | PASS |
| C:model_id | model_id == '500a1f067a9f' | 269 / 269 | PASS |
| C:prompt_version | prompt_version == 'baseline-factuality-v1' | 269 / 269 | PASS |
| C:seed | seed == 42 | 269 / 269 | PASS |
| C:temperature | temperature == 0 | 269 / 269 | PASS |
| C:think | think == False | 269 / 269 | PASS |
| C:tools_enabled | tools_enabled == False | 269 / 269 | PASS |
| C:web_search_enabled | web_search_enabled == False | 269 / 269 | PASS |
| C:external_retrieval_enabled | external_retrieval_enabled == False | 269 / 269 | PASS |
| C:expected_api_cost_usd | expected_api_cost_usd == 0.0 | 269 / 269 | PASS |
| C:outer_fold | outer_fold == 4 | 269 / 269 | PASS |
| C:ollama_version | ollama_version == 0.34.2 where the field is present | 269 / 269 | PASS |
| D1 | identity field types (sentence_id int, query_id str, language str) | 269 / 269 | PASS |
| D2 | identity keys unique within fold | 269 / 269 | PASS |
| D3 | identity set equals the frozen split's fold membership | 1 / 1 | PASS |
| D4 | record count == 269 | 1 / 1 | PASS |
| E_question | input.question == canonical query (stripped) | 269 / 269 | PASS |
| E_candidate | input.candidate_sentence == canonical sentence (stripped) | 269 / 269 | PASS |
| E_context | input.context_texts == canonical context passages (exact) | 269 / 269 | PASS |
| F_formatter_agree | independent formatter == locked module's format_user_input | 269 / 269 | PASS |
| F_exact_prompt | exact_prompt rebuilt from canonical text + locked prompt source matches byte-for-byte | 269 / 269 | PASS |
| F_prompt_hash | full_request_text_sha256 == SHA-256(rebuilt exact_prompt) | 269 / 269 | PASS |
| F_ctx_hash | context_text_sha256 == SHA-256 of each canonical passage | 269 / 269 | PASS |
| G_body_duplicated | request_body_sha256 reproduced by payload [system=SYSTEM_INSTRUCTION, user=SYSTEM_INSTRUCTION+user_input] | 269 / 269 | PASS |
| G_spec_value | request_body_sha256_spec (where present) equals the documented spec | 269 / 269 | PASS |
| H_raw_model | raw_response.model == qwen3:8b | 269 / 269 | PASS |
| H_done | raw_response.done is true | 269 / 269 | PASS |
| H_role | raw message role == assistant | 269 / 269 | PASS |
| H_schema | raw message content is valid JSON matching the locked schema {verdict enum, non-empty rationale}, no extra keys | 269 / 269 | PASS |
| H_matches_stored | raw content verdict and rationale == stored verdict and rationale | 269 / 269 | PASS |
| H_stored_verdict_allowed | stored verdict in {Supported, Not Supported} | 269 / 269 | PASS |
| H_usage_consistent | stored usage counts == raw response counts | 269 / 269 | PASS |
| I_latency_positive | request latency > 0 | 269 / 269 | PASS |
| I_latency_ge_model_duration | client latency >= Ollama total_duration | 269 / 269 | PASS |
| K_attempts_1 | attempts_used == 1 | 269 / 269 | PASS |
| K_retry_errors_empty | retry_errors == [] | 269 / 269 | PASS |
| G_neg_control | negative control: single-delivery payload [user=user_input only] does NOT reproduce any recorded body hash | 269 / 269 | PASS |
| I1 | run_started_utc <= timestamp_utc | 269 / 269 | PASS |
| I2 | timestamps non-decreasing in file order within each run session | 3 / 3 | PASS |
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

- `outer_fold_4.jsonl`: `5f1c6e684b04061a594df6ec5ed64148dd666b0fabb80d0c91e42ee78a2370c0`
- `outer_fold_4_manifest.json`: `ef2d478f3150176c7516decbe8ee1f75f05640960f26ee011a922e6c0b011436`
- `outer_fold_4_environment.json`: `15d6b4ab1de58e90e4e938e7daa03caada5068250bb3dfaa7ebbf14e3416b5ee`
- `outer_fold_4_run.log`: `ee1906fc113c019e86fec5ea81aaf28ab566adfe1efac2a672a27e4f7f26c78a`
