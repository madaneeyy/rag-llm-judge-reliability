# FAJC-RAG outer-test evaluation contract v1.0 — explanation

Machine-readable contract: `evaluation_contract.json` (status `FROZEN`). The evaluator refuses to run if the contract is missing, not frozen, or inconsistent with its locked constants. It records the contract's SHA-256 in every output manifest. This contract was written **before** any outer-test prediction was compared with a gold label.

## Decisions taken from the repository

| # | Decision | Source |
|---|---|---|
| 1 | Gold = `gold_factuality` (Supported 986 / Not Supported 366) from the hash-locked canonical parquet | `configs/experiment.yaml`, `scripts/27_consolidate_baseline_analysis.py` |
| 2 | Binary mapping Not Supported → 0, Supported → 1; verdict strings already equal gold strings | `scripts/27_…::to_binary` |
| 3 | Identity `(outer_fold, language, query_id, sentence_id)`; `query_id` is a string, `sentence_id` an int | `scripts/27_…`, `fajc_heldout_verifier_runner_v1_2.py` |
| 4 | Fold from `splits/memerag_ext_nested_assignments.parquet` by `(language, query_id)`; 274/277/271/261/269 rows | split manifest (PASS), routing manifest |
| 5 | Baseline = `experiments/runs/baseline/{judge}/outer_fold_{k}.jsonl` successes only; `_pre_fix` and smoke runs excluded | `scripts/27_…` |
| 6–7 | ANI/CON = `outer_test_verifiers_v1_2/{judge}/{ani,con}.jsonl` successes; prompt version + instruction hash checked | runner, ANI/CON audits |
| 8 | Routing consumed as-is from the audited parquet (hash-locked) | routing manifest + audit |
| 13 | Metric family follows the baseline analysis (κ, balanced accuracy, accuracy, per-class P/R/F1, failure-conditioned miss rate) | `reports/baseline_analysis_v1/baseline_analysis_manifest.json` |

## Decisions confirmed by the user (the repository did not determine them)

1. **Composition rule `REPLACE_V1`:** ANI/CON-routed rows take the same judge's specialist verdict; NONE rows keep the same judge's vanilla verdict. Nothing in the repository specifies how verdicts are combined. This rule matches the specialists' full-verdict schema and the runner's routed-only design. A one-directional "veto/OR" rule is a legitimate alternative, and it is **not** evaluated as a primary or secondary system. Any later analysis of it must be labelled post hoc.
2. **Cluster unit:** `query_key` (750 query clusters), bootstrapped within outer fold. A sensitivity analysis uses `context_group_id` (736).
3. **Primary endpoint:** paired ΔBA (FAJC − vanilla), one test per judge, Holm-adjusted across the 3 judges. Δκ, Δaccuracy and Δmacro-F1 are secondary, each with its own Holm×3 family.

## Statistical procedure (why)

- Sentences are clustered within queries (up to 38 sentences per query), so ordinary McNemar and sentence-level bootstraps understate the variance. The primary test is a **paired cluster permutation test**: within each query cluster, the two systems' predictions are swapped as a block. This is exact under within-cluster exchangeability, works for any metric (including BA and κ, which are not simple means), and preserves the pairing.
- CIs: **percentile cluster bootstrap**, 10,000 replicates, seed 42, stratified by outer fold because each fold has its own frozen router and threshold. Denominators use resampled row totals. This corrects a defect found in `scripts/27_…::bootstrap_pairwise_difference`, where accuracy deltas were divided by the number of resampled queries.
- The clustered McNemar test (Durkalski 2003) is reported as a secondary check for accuracy. The exact sentence-level McNemar test is reported only as a diagnostic, with its violated independence assumption stated.

## Integrity policy

Fail closed on any missing, duplicate, unexpected, mistyped or cross-fold record, on audit status other than PASS, and on hash drift of any locked input. No row is dropped or back-filled. Historical artefacts are opened read-only, and the evaluator writes only inside `experiments/runs/fajc_rag/outer_test_evaluation_v1_0/`.
