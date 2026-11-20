# FAJC-RAG outer-test evaluation — Stage 1 research architecture (reconstructed)

Status: **Stage 1 reconnaissance complete. No metrics computed. No predictions compared with gold labels.**
Prepared: 2026-11-20. All facts below were read from repository files; paths are relative to `D:\rag-llm-judge-reliability`.

---

## 1. Data and gold labels

| Item | Evidence | Finding |
|---|---|---|
| Canonical dataset | `data/processed/memerag_ext_canonical.parquet` (SHA-256 `8ff748ce…3ad1`, locked in `scripts/27_consolidate_baseline_analysis.py`) | 1,352 rows, 1,352 unique `(language, query_id, sentence_id)`; `sentence_id` is int64; `query_id` is a string such as `10558106#0` (must never be cast to a number). |
| Languages | same | FR 370, ES 276, DE 272, EN 226, HI 208 sentences; 150 queries per language. |
| Authoritative binary target | `configs/experiment.yaml` → `evaluation.primary_memerag_label: gold_factuality`; `scripts/27_…` `EXPECTED_GOLD_VALUES` | `gold_factuality` ∈ {`Supported` 986, `Not Supported` 366}. Strict human majority for all 1,352 rows (`factuality_consensus_type`). No new mapping is required: judge verdicts use the same two strings. |
| Binary encoding | `scripts/27_…::to_binary` | `Not Supported → 0`, `Supported → 1`. |
| Fine-grained category | `gold_fine_grained_factuality` | Used only for strata (ANI = "Adds new information" 233, CON = "Contradiction" 86, controls = Direct paraphrase / Logical conclusion; others exploratory). |

## 2. Folds and dependence structure

- `splits/memerag_ext_nested_assignments.parquet` (SHA-256 `a5691dcb…9164`, manifest status PASS, `uses_gold_labels_for_assignment: false`): 750 queries × `outer_fold` 0–4, 150 queries per fold, 30 per language per fold.
- Sentence rows per fold: 274 / 277 / 271 / 261 / 269 (matches `EXPECTED_SENTENCE_ROWS_PER_FOLD`).
- Fold join key: `(language, query_id)` → `outer_fold`. All 1,352 canonical rows join; the routing parquet's `outer_fold` and `context_group_id` agree 100 % with the split.
- **Clustering:** 750 query clusters (`query_key = language::query_id`). 483 singletons; the largest query has 38 sentences, another 27. The split also isolates 736 exact-context groups (12 groups contain >1 query; no group spans folds). Sentence-level i.i.d. tests are therefore not justified.

## 3. Vanilla baseline (per judge)

| Judge | Provider / model | Location |
|---|---|---|
| `local_qwen3_8b` | ollama / `qwen3:8b` (model_id `500a1f067a9f`) | `experiments/runs/baseline/local_qwen3_8b/outer_fold_{0..4}.jsonl` |
| `gemini_3_5_flash_lite` | google_gemini / `gemini-3.5-flash-lite` | `experiments/runs/baseline/gemini_3_5_flash_lite/outer_fold_{0..4}.jsonl` |
| `groq_gpt_oss_120b` | groq / `openai/gpt-oss-120b` | `experiments/runs/baseline/groq_gpt_oss_120b/outer_fold_{0..4}.jsonl` |

- Prompt `baseline-factuality-v1`, seed 42. A success is `record_type == "baseline_judgment"` (Qwen additionally `status == "success"`); `baseline_failure` / `baseline_run_event` lines are preserved history, not predictions (convention established by `scripts/27_…`).
- Observed: exactly one success per expected key in every judge × fold (e.g. Groq fold 0: 274 judgments + 164 historical failures + 4 events).
- `gemini_3_5_flash_lite_pre_fix/` is a superseded fold-0 run and is **not** a baseline source.
- These are outer-test predictions: the baseline judge has no trainable component, and every row was judged once in its own outer fold.
- Audits: Gemini and Groq folds 0–4 PASS (`reports/baseline/*_independent_audit.json`). Qwen fold 0 PASS. Qwen fold 1: audits v2/v4/v5 FAIL on prompt-hash *reconstruction*; the later forensic audit `outer_fold_1_hash_forensic_audit.json` (v6.1) matches all 277 records to the exact prompt and is PASS. **Qwen folds 2–4: no standalone independent-audit file in the repository** (README says the Qwen baseline was "independently audited"; artefacts may have stayed on Kaggle). `scripts/27_…` re-validated all 1,352 Qwen records for schema, identity, uniqueness and completeness.
- Prior consolidated analysis: `reports/baseline_analysis_v1/` declares **primary metrics = Cohen's κ and balanced accuracy**, secondary = accuracy and per-class P/R/F1; CIs = query-cluster percentile bootstrap, 10,000 replicates, seed 42.

## 4. FAJC-RAG components (frozen, outer-test)

1. **NLI features** — `experiments/runs/fajc_rag/outer_test_nli_features_v1_2/` (mDeBERTa-v3-base-mnli-xnli, pinned revision; 15 aggregate features). Independent audit PASS, 123/123 checks, no problems.
2. **Router** — per-fold logistic regression fitted on that fold's FAJC development partition (`router_v1_2_nli_calibration_policy/outer_fold_k/`), threshold chosen only on the fold's calibration partition (`FAJC_ROUTER_V1_2_CALIBRATION_PROTOCOL.md`). Rule: *if max(P_ANI, P_CON) ≥ t_k route to argmax(ANI, CON), else NONE*. Frozen thresholds t = {0: 0.52, 1: 0.34, 2: 0.40, 3: 0.38, 4: 0.36}.
3. **Routing decisions** — `outer_test_routing_v1_2/outer_test_routing.parquet` (SHA-256 `2c280a21…b916`; status `OUTER_TEST_ROUTING_AUDITED_PASS`; audit PASS 135 checks, probabilities recomputed). Hashes match those recorded by the verifier runs.

   | fold | ANI | CON | NONE | total |
   |---|---|---|---|---|
   | 0 | 76 | 18 | 180 | 274 |
   | 1 | 85 | 46 | 146 | 277 |
   | 2 | 94 | 32 | 145 | 271 |
   | 3 | 89 | 27 | 145 | 261 |
   | 4 | 67 | 53 | 149 | 269 |
   | **all** | **411** | **176** | **765** | **1,352** |

4. **Specialist verifiers** — `fajc_heldout_verifier_runner_v1_2.py` runs one judge × verifier on the rows routed to that verifier only, using the *same model* as that judge's baseline. Output schema is identical to the baseline: `verdict ∈ {Supported, Not Supported}` + `rationale` (`scripts/fajc_verifiers.py`, schema `fajc-verifier-schema-v1`). The provider request contains only the question, five passages and candidate sentence — not the baseline verdict.
   - ANI `fajc-ani-v2-development` (sha `b6362585…462b`): 411/411 unique successes per judge; audit PASS 244/244.
   - CON `fajc-con-v0-development` (sha `03136fe8…45d3`): 176/176 per judge; audit PASS 241/241.
   - Zero duplicate successes. Failure records are preserved (Gemini ANI 1, CON 1; Groq ANI 4, CON 3; Qwen ANI 1).
   - Manifest status `…PENDING_INDEPENDENT_AUDIT` is historical; the audits are separate files and will not be edited.

## 5. Final FAJC-RAG prediction — what is and is not established

Established from code and artifacts:
- ANI rows → ANI-specialist verdict exists from the same judge; CON rows → CON verdict exists; NONE rows → **no specialist output exists**, so the only available prediction from that judge is its vanilla baseline verdict.
- Specialists predict the full binary target (not a "failure detected" flag), so their verdict is directly usable as a final verdict.

**Not established anywhere in the repository:** an explicit rule for combining the specialist verdict with the baseline verdict on routed rows. Searches for fallback / override / final-verdict / composition logic across all `.py`, `.md`, `.yaml`, `.json`, `.ps1` files found nothing. `scripts/30_train_fajc_router_crossfit_v1_1.py` refers to a "research proposal" that is not in the repository, and `paper/` is empty. Candidate rules (replace vs. veto/OR) give different outer-test results, so the rule must be fixed **before** scoring. → **Gate for Stage 2.**

## 6. Pre-existing defect found in the baseline analysis

In `scripts/27_consolidate_baseline_analysis.py::bootstrap_pairwise_difference`, `total_rows = multiplicities.sum()` counts resampled **queries** (750), not sentence rows. So the bootstrap accuracy difference is divided by ~750 instead of ~1,352, which inflates it by ~1.8×. Evidence: in `reports/baseline_analysis_v1/baseline_pairwise_differences.csv` every accuracy point estimate lies outside its own CI (Gemini − Groq = −0.070, CI [−0.171, −0.085]). The balanced-accuracy and κ CIs are not affected. The historical file is left unchanged; the new evaluator uses a correct ratio estimator (Σ multiplicity × cluster-row-count in the denominator) and includes a unit test against this defect.

## 7. Cost/usage data available

- Baseline usage: Groq `prompt_tokens`/`completion_tokens`/`total_tokens`; Gemini **only `total_tokens`**; Qwen `prompt_eval_count`/`eval_count`. All have `request_latency_seconds`. All have `expected_api_cost_usd = 0.0` (free tiers / local).
- Specialist usage: per-record `usage` and `latency_seconds`; **Qwen specialist `usage` is empty `{}`**, so only latency is available for it.
- No pricing table is in the repository. Monetary costs will be reported as measured ($0 on the tiers used) and will not be estimated.

## 8. APE-RAG

`experiments/runs/ape/` and `reports/ape/` are empty, no APE script exists, and the only mention is `methods.ape: true` in `configs/experiment.yaml`. **No APE-RAG predictions exist, so a comparison is impossible.** This does not block the baseline-vs-FAJC evaluation.
