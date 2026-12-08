# Pipeline scripts

The scripts are numbered in the order they were run. Run them from the repository root (`python scripts/<name>.py`).
They are kept exactly as used, including versions that were later superseded, because run manifests and audit reports
refer to them by name. Several numbers occur twice: from stage 2 on, the router and the specialist prompts were
developed in parallel.

None of these scripts needs to be run to reproduce the paper's numbers; see the main [README](../README.md).

## Stage 0 — Dataset (MEMERAG-EXT)

| Script | Purpose |
|---|---|
| `01_audit_memerag.py`, `02_inspect_memerag_schema.py` | Audit the official release and its schema |
| `03_verify_memerag_majority.py` | Check the released labels against the individual annotator votes |
| `04_freeze_and_build_memerag.py`, `05_inspect_canonical_schema.py` | Freeze the verified data and build the canonical table (`data/processed/`) |
| `06_build_memerag_nested_splits.py`, `07_audit_memerag_nested_splits.py` | Build and independently audit the five outer folds (`splits/`). Queries sharing any identical passage are merged into one of 736 context groups, and whole groups are assigned to folds. |

## Stage 1 — Vanilla judges

| Script | Purpose |
|---|---|
| `08_audit_baseline_setup.py`, `09_free_provider_preflight.py` | Environment and provider checks (no generation) |
| `10_baseline_smoke_test.py` – `15_freeze_baseline_smoke.py`, `17_qwen_smoke_test.py` | Smoke tests and structured-output probes; `12_…2_5_flash_lite` probed a fallback model that was not used |
| `16_run_baseline_live.py` | Vanilla runs of the hosted judges (Gemini 3.5 Flash-Lite, GPT-OSS-120B via Groq) |
| `16_run_qwen_baseline_hardened.py` | Vanilla run of Qwen3-8B (Ollama) |
| `18_…` – `26_audit_*_baseline_fold*.py` | Independent per-fold audits of the vanilla runs |
| `27_consolidate_baseline_analysis.py` | Consolidated baseline analysis (`reports/baseline_analysis_v1/`) |

## Stage 2 — FAJC-RAG development

**Development data**

| Script | Purpose |
|---|---|
| `28_prepare_fajc_nested_development.py`, `29_audit_fajc_nested_development.py` | Development and calibration partitions within each fold, and their audit |

**Router** — only the v1.2 NLI router was used in the evaluation. The earlier routers failed their development checks
and were replaced through recorded amendments ([`docs/amendments/`](../docs/amendments/)) before any test call.

| Script | Status | Purpose |
|---|---|---|
| `30_train_fajc_router_crossfit.py`, `31_audit_fajc_router_packages.py` | Superseded | Original embedding router with a TF-IDF variant (v0); replaced after an input-truncation problem was found ([`FAJC_ROUTER_V1_AMENDMENT.md`](../docs/amendments/FAJC_ROUTER_V1_AMENDMENT.md)) |
| `30_…_v1.py`, `30_…_v1_1.py`, `31_…_v1.py`, `31_…_v1_1.py` | Superseded | Corrected, candidate-preserving windowed embedding router with a TF-IDF variant; both failed the development check (embedding: mean ANI-vs-NONE ROC-AUC 0.493; TF-IDF: predicted almost only NONE; [`FAJC_ROUTER_V1_2_AMENDMENT.md`](../docs/amendments/FAJC_ROUTER_V1_2_AMENDMENT.md)) |
| `32_extract_fajc_nli_features_v1_2.py`, `33_audit_fajc_nli_features_v1_2.py` | **Used** | NLI features on development data, and their audit |
| `34_evaluate_fajc_nli_router_dev_cv_v1_2.py` | **Used** | Query-grouped cross-validation of the NLI router on development data |
| `35_calibrate_fajc_nli_router_v1_2.py`, `36_audit_fajc_nli_calibration_v1_2.py` | **Used** | Fit the router per fold, select its threshold on calibration data ([`FAJC_ROUTER_V1_2_CALIBRATION_PROTOCOL.md`](../docs/amendments/FAJC_ROUTER_V1_2_CALIBRATION_PROTOCOL.md)), and audit the packages |

**Specialist prompts**

| Script | Purpose |
|---|---|
| `fajc_verifiers.py` | Intermediate version of the specialist prompts (ANI v1, CON v0), cited by the frozen evaluation contract for the verdict schema. `src/prompts/fajc_verifiers.py` is the first draft (ANI v0). |
| `32_validate_fajc_verifier_spec.py`, `32b_validate_fajc_verifier_runner.py` | Checks of the prompt specification and the request runner |
| `33_run_fajc_verifier_development.py` | **Defines the final specialist prompts (ANI v2, CON v0)** and runs them on development data for Qwen3-8B. The hosted runners and the test-fold runner load the prompts from this file. |
| `34_run_fajc_hosted_verifier_development.py`, `35_run_fajc_hosted_verifier_development_sync.py` | Specialist runs on development data, hosted judges (the `_sync` version restarted Gemini with synchronous calls) |
| `34_audit_fajc_ani_development.py` | Audit of the ANI development runs |
| `fajc_joint_development_audit.py`, `fajc_joint_development_audit_v2.py` | Joint audit of all development runs; `_v2` produced the outputs used in the paper |

## Stage 3 — Test folds

See [`outer_test/README.md`](outer_test/README.md).

## Stage 4 — Evaluation

`fajc_outer_test_evaluation_v1_0.py` in the repository root applies the frozen evaluation contract
(`experiments/runs/fajc_rag/outer_test_evaluation_v1_0/evaluation_contract.json`).
