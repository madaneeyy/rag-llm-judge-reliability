# FAJC-RAG vs. vanilla judge — five-fold held-out outer-test evaluation (v1.0)

Generated 2026-11-20T12:08:10.031737+00:00 by `fajc_outer_test_evaluation_v1_0.py` (sha256 `0b1a264e60a94a18…`). Contract `evaluation_contract.json` sha256 `d48b5946f2658c67…`. No provider calls were made.

## 1. Methodology (summary)

- **Population:** all 1,352 MEMERAG-EXT answer sentences (750 queries, 5 languages). Each sentence is held out in exactly one of five query-grouped outer folds (274/277/271/261/269).
- **Target:** human-majority `gold_factuality` (Supported 986 / Not Supported 366).
- **Vanilla:** each judge's `baseline-factuality-v1` verdict.
- **FAJC-RAG (rule REPLACE_V1, confirmed before scoring):** an outer-fold-specific NLI router (frozen on development/calibration data) sends each sentence to ANI, CON or NONE. ANI/CON rows take the *same judge's* specialist verdict; NONE rows keep the same judge's vanilla verdict.
- **Inference:** paired query-cluster bootstrap stratified by fold (10,000 reps, seed 42) for 95% percentile CIs. Two-sided paired cluster permutation test (10,000 within-query swaps, seed 43). 750 query clusters.
- **Primary endpoint:** ΔBA = BA(FAJC) − BA(vanilla) per judge, Holm-adjusted across 3 judges. Secondary: Δκ, Δaccuracy, Δmacro-F1, each its own Holm×3 family. Everything else is descriptive.

## 2. Data integrity

Integrity status **PASS**: 141/141 checks passed. The checks cover hash locks on canonical/split/routing inputs, ANI/CON/routing/NLI audits (PASS, 0 problems), and byte-identity of every specialist JSONL with its audited hash. Each judge had exactly one successful baseline prediction for all 1,352 identities and exactly one specialist prediction for each of its 411 ANI- and 176 CON-routed identities. There were no duplicate or unexpected keys and no type coercion. Failure-history records were preserved and excluded from predictions. Routing was recomputed from the stored probabilities and frozen thresholds.

Warnings (do not block scoring):

- baseline: no PASS independent audit file in repository: local_qwen3_8b fold 2
- baseline: no PASS independent audit file in repository: local_qwen3_8b fold 3
- baseline: no PASS independent audit file in repository: local_qwen3_8b fold 4

Route distribution (identical for all judges): ANI 411 (30.4%), CON 176 (13.0%), NONE 765 (56.6%).

## 3. Primary and secondary results (pooled out-of-fold, n = 1,352 per judge)

| Judge | BA vanilla | BA FAJC | ΔBA [95% CI] | perm. p | Holm p | κ vanilla | κ FAJC | Δκ [95% CI] | Holm p (κ) |
|---|---|---|---|---|---|---|---|---|---|
| Qwen 3 8B | 0.749 [0.706, 0.789] | 0.709 [0.658, 0.759] | **-0.040** [-0.064, -0.021] | 0.0002 | 0.0006 | 0.507 | 0.438 | -0.069 [-0.114, -0.031] | 0.0015 |
| Gemini 3.5 Flash Lite | 0.806 [0.777, 0.831] | 0.805 [0.774, 0.833] | **-0.001** [-0.016, +0.013] | 0.9095 | 0.9095 | 0.513 | 0.531 | +0.018 [-0.007, +0.043] | 0.1664 |
| Groq GPT-OSS 120B | 0.836 [0.804, 0.864] | 0.807 [0.770, 0.841] | **-0.029** [-0.049, -0.011] | 0.0012 | 0.0024 | 0.625 | 0.579 | -0.046 [-0.080, -0.014] | 0.0066 |

| Judge | Acc vanilla | Acc FAJC | ΔAcc [95% CI] | Holm p | clustered McNemar p | Macro-F1 vanilla | Macro-F1 FAJC | ΔMacro-F1 [95% CI] | Holm p |
|---|---|---|---|---|---|---|---|---|---|
| Qwen 3 8B | 0.808 | 0.788 | -0.020 [-0.035, -0.007] | 0.0159 | 0.0051 | 0.753 | 0.719 | -0.035 [-0.058, -0.016] | 0.0012 |
| Gemini 3.5 Flash Lite | 0.771 | 0.787 | +0.016 [+0.004, +0.029] | 0.0234 | 0.0105 | 0.749 | 0.761 | +0.012 [-0.001, +0.025] | 0.0696 |
| Groq GPT-OSS 120B | 0.841 | 0.824 | -0.017 [-0.030, -0.004] | 0.0234 | 0.0126 | 0.812 | 0.789 | -0.023 [-0.040, -0.007] | 0.0072 |

### Per-class metrics and confusion matrices

| Judge | System | NS precision | NS recall | NS F1 | S precision | S recall | S F1 | TN (NS→NS) | FP (NS→S) | FN (S→NS) | TP (S→S) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen 3 8B | vanilla | 0.654 | 0.620 | 0.637 | 0.862 | 0.878 | 0.870 | 227 | 139 | 120 | 866 |
| Qwen 3 8B | fajc | 0.628 | 0.536 | 0.578 | 0.837 | 0.882 | 0.859 | 196 | 170 | 116 | 870 |
| Gemini 3.5 Flash Lite | vanilla | 0.547 | 0.883 | 0.676 | 0.944 | 0.729 | 0.823 | 323 | 43 | 267 | 719 |
| Gemini 3.5 Flash Lite | fajc | 0.572 | 0.844 | 0.682 | 0.930 | 0.766 | 0.840 | 309 | 57 | 231 | 755 |
| Groq GPT-OSS 120B | vanilla | 0.667 | 0.825 | 0.737 | 0.929 | 0.847 | 0.886 | 302 | 64 | 151 | 835 |
| Groq GPT-OSS 120B | fajc | 0.647 | 0.770 | 0.703 | 0.908 | 0.844 | 0.875 | 282 | 84 | 154 | 832 |

Support: Not Supported (NS) = 366, Supported (S) = 986. Confusion cells are written gold→prediction.

### Prediction transitions (vanilla → FAJC), whole population

| Judge | changed | S→NS | NS→S | incorrect→correct | correct→incorrect | net corrected | net per 1,000 |
|---|---|---|---|---|---|---|---|
| Qwen 3 8B | 57 | 11 | 46 | 15 | 42 | -27 | -20.0 |
| Gemini 3.5 Flash Lite | 70 | 10 | 60 | 46 | 24 | +22 | +16.3 |
| Groq GPT-OSS 120B | 79 | 31 | 48 | 28 | 51 | -23 | -17.0 |

Cross-judge descriptive summary: mean ΔBA over the three judges = -0.023 [-0.036, -0.012]. This uses a joint cluster bootstrap and is not a pooled test, since the same sentence judged by three models is not three independent observations.

### Sensitivity: context-group clusters (736)

| Judge | ΔBA | 95% CI | permutation p |
|---|---|---|---|
| Qwen 3 8B | -0.040 | [-0.063, -0.020] | <0.0001 |
| Gemini 3.5 Flash Lite | -0.001 | [-0.016, +0.013] | 0.9081 |
| Groq GPT-OSS 120B | -0.029 | [-0.048, -0.011] | 0.0020 |

### Diagnostic: exact sentence-level McNemar (independence assumption violated)

| Judge | b (vanilla✓ FAJC✗) | c (vanilla✗ FAJC✓) | exact p |
|---|---|---|---|
| Qwen 3 8B | 42 | 15 | 0.0005 |
| Gemini 3.5 Flash Lite | 24 | 46 | 0.0115 |
| Groq GPT-OSS 120B | 51 | 28 | 0.0128 |

## 4. Fold-level results

| Judge | Fold | n | ANI/CON/NONE | BA vanilla | BA FAJC | ΔBA [95% CI] | Acc vanilla | Acc FAJC |
|---|---|---|---|---|---|---|---|---|
| Qwen 3 8B | 0 | 274 | 76/18/180 | 0.753 | 0.704 | -0.049 [-0.091, -0.015] | 0.836 | 0.814 |
| Qwen 3 8B | 1 | 277 | 85/46/146 | 0.787 | 0.771 | -0.015 [-0.054, +0.009] | 0.812 | 0.801 |
| Qwen 3 8B | 2 | 271 | 94/32/145 | 0.747 | 0.679 | -0.069 [-0.121, -0.015] | 0.797 | 0.768 |
| Qwen 3 8B | 3 | 261 | 89/27/145 | 0.684 | 0.666 | -0.018 [-0.053, +0.013] | 0.774 | 0.774 |
| Qwen 3 8B | 4 | 269 | 67/53/149 | 0.753 | 0.693 | -0.060 [-0.121, -0.010] | 0.822 | 0.784 |
| Gemini 3.5 Flash Lite | 0 | 274 | 76/18/180 | 0.813 | 0.817 | +0.005 [-0.026, +0.031] | 0.770 | 0.792 |
| Gemini 3.5 Flash Lite | 1 | 277 | 85/46/146 | 0.848 | 0.842 | -0.007 [-0.049, +0.018] | 0.812 | 0.816 |
| Gemini 3.5 Flash Lite | 2 | 271 | 94/32/145 | 0.771 | 0.789 | +0.017 [-0.004, +0.045] | 0.738 | 0.764 |
| Gemini 3.5 Flash Lite | 3 | 261 | 89/27/145 | 0.792 | 0.771 | -0.021 [-0.052, +0.010] | 0.770 | 0.774 |
| Gemini 3.5 Flash Lite | 4 | 269 | 67/53/149 | 0.785 | 0.786 | +0.001 [-0.042, +0.047] | 0.762 | 0.788 |
| Groq GPT-OSS 120B | 0 | 274 | 76/18/180 | 0.844 | 0.824 | -0.020 [-0.052, +0.015] | 0.839 | 0.832 |
| Groq GPT-OSS 120B | 1 | 277 | 85/46/146 | 0.876 | 0.842 | -0.034 [-0.080, -0.007] | 0.866 | 0.838 |
| Groq GPT-OSS 120B | 2 | 271 | 94/32/145 | 0.828 | 0.791 | -0.037 [-0.091, +0.003] | 0.838 | 0.819 |
| Groq GPT-OSS 120B | 3 | 261 | 89/27/145 | 0.800 | 0.734 | -0.067 [-0.122, -0.011] | 0.828 | 0.797 |
| Groq GPT-OSS 120B | 4 | 269 | 67/53/149 | 0.812 | 0.816 | +0.004 [-0.040, +0.046] | 0.833 | 0.833 |

Unweighted mean of the five fold BAs (shown for reference; the pooled values above are the endpoint):

- Qwen 3 8B: vanilla 0.745, FAJC 0.703
- Gemini 3.5 Flash Lite: vanilla 0.802, FAJC 0.801
- Groq GPT-OSS 120B: vanilla 0.832, FAJC 0.801

## 5. Routing diagnostics (descriptive; route-conditioned subsets are selected, not random)

| Judge | Route | n | gold NS share | Acc vanilla | Acc FAJC | ΔAcc [95% CI] | NS recall van→FAJC | S recall van→FAJC | inc→cor | cor→inc |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen 3 8B | ANI | 411 | 0.431 | 0.752 | 0.703 | -0.049 [-0.090, -0.010] | 0.650→0.520 | 0.829→0.842 | 11 | 31 |
| Qwen 3 8B | CON | 176 | 0.312 | 0.739 | 0.699 | -0.040 [-0.085, +0.000] | 0.691→0.545 | 0.760→0.769 | 4 | 11 |
| Qwen 3 8B | NONE | 765 | 0.175 | 0.855 | 0.855 | +0.000 [+0.000, +0.000] | 0.552→0.552 | 0.919→0.919 | 0 | 0 |
| Gemini 3.5 Flash Lite | ANI | 411 | 0.431 | 0.737 | 0.774 | +0.036 [+0.005, +0.071] | 0.915→0.870 | 0.603→0.701 | 28 | 13 |
| Gemini 3.5 Flash Lite | CON | 176 | 0.312 | 0.722 | 0.761 | +0.040 [-0.015, +0.098] | 0.818→0.709 | 0.678→0.785 | 18 | 11 |
| Gemini 3.5 Flash Lite | NONE | 765 | 0.175 | 0.800 | 0.800 | +0.000 [+0.000, +0.000] | 0.866→0.866 | 0.786→0.786 | 0 | 0 |
| Groq GPT-OSS 120B | ANI | 411 | 0.431 | 0.808 | 0.771 | -0.036 [-0.074, +0.000] | 0.864→0.763 | 0.765→0.778 | 21 | 36 |
| Groq GPT-OSS 120B | CON | 176 | 0.312 | 0.773 | 0.727 | -0.045 [-0.097, +0.005] | 0.800→0.764 | 0.760→0.711 | 7 | 15 |
| Groq GPT-OSS 120B | NONE | 765 | 0.175 | 0.875 | 0.875 | +0.000 [+0.000, +0.000] | 0.784→0.784 | 0.894→0.894 | 0 | 0 |

Human router-target composition of each route (gold fine-grained category mapped to ANI/CON/NONE; same for all judges):

- routed ANI: {'NONE': 249, 'ANI': 146, 'CON': 16}
- routed CON: {'NONE': 132, 'ANI': 30, 'CON': 14}
- routed NONE: {'NONE': 652, 'ANI': 57, 'CON': 56}

NONE rows are identical to vanilla by construction (Δ = 0). Routed-subset accuracies describe specialists on router-selected, NS-enriched cases and are not comparable with population-level metrics.

### Failure-conditioned rates (as in the baseline analysis)

| Judge | Category | role | n | P(pred S) vanilla | P(pred S) FAJC | Δ [95% CI] |
|---|---|---|---|---|---|---|
| Qwen 3 8B | Adds new information | primary_failure | 233 | 0.391 | 0.524 | +0.133 [+0.080, +0.187] |
| Qwen 3 8B | Contradiction | primary_failure | 86 | 0.244 | 0.233 | -0.012 [-0.057, +0.000] |
| Qwen 3 8B | Direct paraphrase | supported_control | 456 | 0.908 | 0.904 | -0.004 [-0.020, +0.010] |
| Qwen 3 8B | Logical conclusion | supported_control | 404 | 0.859 | 0.869 | +0.010 [-0.007, +0.029] |
| Gemini 3.5 Flash Lite | Adds new information | primary_failure | 233 | 0.129 | 0.180 | +0.052 [+0.020, +0.085] |
| Gemini 3.5 Flash Lite | Contradiction | primary_failure | 86 | 0.035 | 0.047 | +0.012 [+0.000, +0.057] |
| Gemini 3.5 Flash Lite | Direct paraphrase | supported_control | 456 | 0.752 | 0.796 | +0.044 [+0.022, +0.069] |
| Gemini 3.5 Flash Lite | Logical conclusion | supported_control | 404 | 0.678 | 0.705 | +0.027 [+0.008, +0.048] |
| Groq GPT-OSS 120B | Adds new information | primary_failure | 233 | 0.193 | 0.236 | +0.043 [+0.005, +0.085] |
| Groq GPT-OSS 120B | Contradiction | primary_failure | 86 | 0.070 | 0.116 | +0.047 [+0.008, +0.150] |
| Groq GPT-OSS 120B | Direct paraphrase | supported_control | 456 | 0.871 | 0.882 | +0.011 [-0.005, +0.028] |
| Groq GPT-OSS 120B | Logical conclusion | supported_control | 404 | 0.814 | 0.795 | -0.020 [-0.043, +0.003] |

For failure categories, P(pred Supported) is the miss rate (lower is better). For control categories it is 1 − false-rejection rate (higher is better). Exploratory rare categories are in `per_judge_metrics.json`.

## 6. Language-level results (exploratory)

| Judge | Lang | n | BA vanilla | BA FAJC | ΔBA [95% CI] |
|---|---|---|---|---|---|
| Qwen 3 8B | DE | 272 | 0.768 | 0.731 | -0.037 [-0.075, -0.002] |
| Qwen 3 8B | EN | 226 | 0.717 | 0.666 | -0.051 [-0.105, +0.000] |
| Qwen 3 8B | ES | 276 | 0.757 | 0.709 | -0.048 [-0.092, -0.012] |
| Qwen 3 8B | FR | 370 | 0.737 | 0.711 | -0.026 [-0.077, +0.003] |
| Qwen 3 8B | HI | 208 | 0.793 | 0.737 | -0.057 [-0.117, -0.000] |
| Gemini 3.5 Flash Lite | DE | 272 | 0.750 | 0.749 | -0.001 [-0.034, +0.029] |
| Gemini 3.5 Flash Lite | EN | 226 | 0.889 | 0.881 | -0.008 [-0.045, +0.033] |
| Gemini 3.5 Flash Lite | ES | 276 | 0.763 | 0.795 | +0.032 [+0.011, +0.061] |
| Gemini 3.5 Flash Lite | FR | 370 | 0.836 | 0.818 | -0.018 [-0.051, +0.003] |
| Gemini 3.5 Flash Lite | HI | 208 | 0.786 | 0.796 | +0.010 [-0.036, +0.057] |
| Groq GPT-OSS 120B | DE | 272 | 0.803 | 0.758 | -0.045 [-0.105, +0.006] |
| Groq GPT-OSS 120B | EN | 226 | 0.875 | 0.850 | -0.025 [-0.072, +0.000] |
| Groq GPT-OSS 120B | ES | 276 | 0.809 | 0.775 | -0.034 [-0.099, +0.024] |
| Groq GPT-OSS 120B | FR | 370 | 0.871 | 0.854 | -0.017 [-0.045, +0.005] |
| Groq GPT-OSS 120B | HI | 208 | 0.825 | 0.781 | -0.044 [-0.089, -0.001] |

## 7. Efficiency and cost (measured values only)

| Judge | Stage | requests | total tokens | input tokens | output tokens | latency total (s) | latency mean (s) |
|---|---|---|---|---|---|---|---|
| Qwen 3 8B | baseline, all rows | 1352 | 2,338,257 | 2,256,858 | 81,399 | 4237 | 3.13 |
| Qwen 3 8B | baseline, routed rows | 587 | 1,031,483 | 995,879 | 35,604 | 1885 | 3.21 |
| Qwen 3 8B | specialists (ANI+CON) | 587 | unavailable | unavailable | unavailable | 50709 | 86.39 |
| Gemini 3.5 Flash Lite | baseline, all rows | 1352 | 2,089,447 | unavailable | unavailable | 11182 | 8.27 |
| Gemini 3.5 Flash Lite | baseline, routed rows | 587 | 929,137 | unavailable | unavailable | 4732 | 8.06 |
| Gemini 3.5 Flash Lite | specialists (ANI+CON) | 587 | 1,068,836 | 861,332 | 33,626 | 2284 | 3.89 |
| Groq GPT-OSS 120B | baseline, all rows | 1352 | 2,300,341 | 1,831,135 | 469,206 | 13313 | 9.85 |
| Groq GPT-OSS 120B | baseline, routed rows | 587 | 1,023,786 | 804,935 | 218,851 | 5809 | 9.90 |
| Groq GPT-OSS 120B | specialists (ANI+CON) | 587 | 1,171,005 | 945,552 | 225,453 | 3829 | 6.52 |

- Qwen 3 8B: LLM calls vanilla 1352; FAJC as executed 1939 (+43.4%); FAJC as deployed under REPLACE_V1 1352 (routed rows need no baseline call). Item-level failure records: {'baseline': 0, 'baseline_run_events': 0, 'specialist_ani': 1, 'specialist_con': 0}.
- Gemini 3.5 Flash Lite: LLM calls vanilla 1352; FAJC as executed 1939 (+43.4%); FAJC as deployed under REPLACE_V1 1352 (routed rows need no baseline call). Item-level failure records: {'baseline': 46, 'baseline_run_events': 3, 'specialist_ani': 1, 'specialist_con': 1}.
- Groq GPT-OSS 120B: LLM calls vanilla 1352; FAJC as executed 1939 (+43.4%); FAJC as deployed under REPLACE_V1 1352 (routed rows need no baseline call). Item-level failure records: {'baseline': 164, 'baseline_run_events': 28, 'specialist_ani': 4, 'specialist_con': 3}.
- NLI router feature extraction (all 1,352 rows, one run, shared by all judges): elapsed 5410.972 s on device `cpu`.
- Monetary cost: every record has `expected_api_cost_usd = 0.0` (local Ollama and free provider tiers). No pricing source exists in the repository, so no paid-tier estimate is made. Token data is missing for the Gemini baseline input/output split (only `total_tokens` is recorded) and for all Qwen specialist calls (`usage` is empty). These cells are shown as unavailable and are not imputed.

## 8. APE-RAG comparison

Status **NOT_AVAILABLE**: `experiments/runs/ape/` and `reports/ape/` contain no prediction artefacts and no APE runner exists. No third-system comparison is possible, and none is approximated.

## 9. Limitations

- **Composition rule** REPLACE_V1 is not written in any pre-existing repository file. The user confirmed it before scoring, and it was frozen in the contract. A veto/OR rule was not evaluated.
- **Prompt status:** specialist prompts carry `-development` version tags. They were frozen and hash-checked for this run, but they were developed on the same outer-training data as the router.
- **Router selection:** routes come from development-fitted, calibration-thresholded routers. Route-conditioned results reflect selection effects.
- **Baseline audits:** Qwen folds 2–4 have no standalone audit file in the repository, and Qwen fold 1 relies on the forensic hash audit after earlier auditor-side FAILs. All baseline records were revalidated here.
- **Prior bug:** the accuracy-difference CIs in `reports/baseline_analysis_v1/baseline_pairwise_differences.csv` are inflated (`scripts/27` divides by resampled query count). They are not used here.
- **Generalisation:** one benchmark (MEMERAG-EXT), 1,352 sentences, 750 queries. Cluster-level uncertainty is substantial, and per-fold and per-language strata are small.
- **Latency comparability:** the Qwen baseline and Qwen specialist runs were executed on different hosts. The baseline manifests record `/kaggle/working/...` output paths, and a specialist failure record shows a local Windows connection error (`WinError 10061`). The baseline-vs-specialist latency difference therefore cannot reliably be attributed to the FAJC-RAG method. Hosted-provider latencies also include queueing and rate-limit effects that were not controlled.
- **Other:** the NLI checkpoint's upstream training data has not been audited for overlap with the benchmark. Usage fields differ by provider.

## 10. Interpretation (generated from the pre-registered decision rule)

- **Qwen 3 8B:** FAJC-RAG balanced accuracy is lower by 4.0 pp (95% CI [-0.064, -0.021]; Holm-adjusted p = 0.0006). This difference is statistically supported at family-wise α = 0.05.
- **Gemini 3.5 Flash Lite:** FAJC-RAG balanced accuracy is lower by 0.1 pp (95% CI [-0.016, +0.013]; Holm-adjusted p = 0.9095). This difference is **not** statistically supported at family-wise α = 0.05.
- **Groq GPT-OSS 120B:** FAJC-RAG balanced accuracy is lower by 2.9 pp (95% CI [-0.049, -0.011]; Holm-adjusted p = 0.0024). This difference is statistically supported at family-wise α = 0.05.

Secondary families (Holm×3 each; supporting evidence only):
- Δcohen_kappa: Qwen 3 8B -0.069 (Holm p 0.0015, significant); Gemini 3.5 Flash Lite +0.018 (Holm p 0.1664); Groq GPT-OSS 120B -0.046 (Holm p 0.0066, significant)
- Δaccuracy: Qwen 3 8B -0.020 (Holm p 0.0159, significant); Gemini 3.5 Flash Lite +0.016 (Holm p 0.0234, significant); Groq GPT-OSS 120B -0.017 (Holm p 0.0234, significant)
- Δmacro_f1: Qwen 3 8B -0.035 (Holm p 0.0012, significant); Gemini 3.5 Flash Lite +0.012 (Holm p 0.0696); Groq GPT-OSS 120B -0.023 (Holm p 0.0072, significant)
- Note (Gemini 3.5 Flash Lite): Δaccuracy is significant but the primary ΔBA is not. Compared with vanilla, the FAJC-RAG predictions for this judge have higher Supported recall (0.729→0.766) and lower Not Supported recall (0.883→0.844). Supported is the majority class (73% of sentences), so accuracy weights Supported recall more heavily than balanced accuracy does. The two metrics can therefore diverge, as observed here. This is a description of the observed metrics, not evidence for a specific mechanism.

Practical significance and cost:
- Qwen 3 8B: -4.0 pp BA; net -20.0 correct verdicts per 1,000 sentences; 587 extra specialist calls as executed (+43.4%), or the same 1352 LLM calls as vanilla if deployed with REPLACE_V1, plus NLI routing on every sentence.
- Gemini 3.5 Flash Lite: -0.1 pp BA; net +16.3 correct verdicts per 1,000 sentences; 587 extra specialist calls as executed (+43.4%), or the same 1352 LLM calls as vanilla if deployed with REPLACE_V1, plus NLI routing on every sentence.
- Groq GPT-OSS 120B: -2.9 pp BA; net -17.0 correct verdicts per 1,000 sentences; 587 extra specialist calls as executed (+43.4%), or the same 1352 LLM calls as vanilla if deployed with REPLACE_V1, plus NLI routing on every sentence.

Statistical support is judged only on the primary family. Secondary metrics, routes, folds and languages are context, not confirmation.
