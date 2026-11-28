# Gap 2 Gate 2: independent v1.1 results vs original FAJC-RAG evaluation

Rendered from `gate2_explicit_comparison.json` (created 2026-11-20T16:14:44.179083+00:00). Tolerances are the frozen v1.1 functions: frozen v1.1 point_tol / mc_tol_ci (4√2·sd_seed PASS, 8√2·sd_seed FAIL) / mc_tol_p (4·SE PASS, 8·SE FAIL).

## 0. Verdicts

**Frozen comparator** (`independent_review_v1_1.py --compare --approved-by-user`): overall **INCONCLUSIVE**.

| Component | Frozen verdict | Item statuses |
|---|---|---|
| pooled_point_metrics | INCONCLUSIVE | {'INCONCLUSIVE': 54} |
| counts | PASS | {'PASS': 18} |
| fold_metrics | INCONCLUSIVE | {'NOT_FOUND': 270} |
| permutation_tests | PASS | {'NOT_FOUND': 12, 'PASS': 12} |
| bootstrap_cis | INCONCLUSIVE | {'NOT_FOUND': 24} |
| mcnemar | INCONCLUSIVE | {'NOT_FOUND': 9} |
| holm_decisions | PASS | {} |

The frozen comparator's INCONCLUSIVE verdict comes **only from key matching**: 0 items FAILED. Its value-blind matcher could not map 54 pooled items, which were ambiguous because the original nests CIs under `ci95`, a token the frozen exclusion list does not recognise. Another 315 items were NOT_FOUND because fold rows, CIs, McNemar and p-values sit under different key names. That verdict is preserved unchanged.

**Explicit-key comparison** (`gate2_explicit_comparison.py`, read-only, frozen tolerances): 743 items. EXACT 717, EXPECTED_METHOD 8, NOT_COMPARABLE 18. **UNEXPECTED: 0. INVESTIGATE: 0.**

| Section | EXACT | ROUNDING_ONLY | EXPECTED_METHOD | INVESTIGATE | UNEXPECTED | NOT_COMPARABLE |
|---|---:|---:|---:|---:|---:|---:|
| pooled point | 36 | 0 | 0 | 0 | 0 | 0 |
| per-class | 36 | 0 | 0 | 0 | 0 | 0 |
| confusion | 24 | 0 | 0 | 0 | 0 | 0 |
| counts | 12 | 0 | 0 | 0 | 0 | 0 |
| pooled delta | 18 | 0 | 0 | 0 | 0 | 0 |
| bootstrap CI (query) | 108 | 0 | 0 | 0 | 0 | 0 |
| permutation (query) | 24 | 0 | 0 | 0 | 0 | 0 |
| Holm | 24 | 0 | 0 | 0 | 0 | 0 |
| McNemar | 15 | 0 | 0 | 0 | 0 | 0 |
| context-group sensitivity | 4 | 0 | 8 | 0 | 0 | 0 |
| transitions | 15 | 0 | 0 | 0 | 0 | 0 |
| unweighted fold mean | 24 | 0 | 0 | 0 | 0 | 0 |
| effective n | 0 | 0 | 0 | 0 | 0 | 3 |
| fold | 375 | 0 | 0 | 0 | 0 | 15 |
| cross-judge (descriptive) | 2 | 0 | 0 | 0 | 0 | 0 |

## 1. Primary endpoint: balanced accuracy

| Judge | Quantity | Independent | Original | |Δ| | Class |
|---|---|---:|---:|---:|---|
| Qwen 3 8B | BA vanilla | +0.749257 | +0.749257 | 0.00e+00 | EXACT |
| Qwen 3 8B | BA FAJC | +0.708936 | +0.708936 | 0.00e+00 | EXACT |
| Qwen 3 8B | ΔBA | -0.040321 | -0.040321 | 0.00e+00 | EXACT |
| Qwen 3 8B | ΔBA CI low | -0.063760 | -0.063760 | 0.00e+00 | EXACT |
| Qwen 3 8B | ΔBA CI high | -0.020662 | -0.020662 | 0.00e+00 | EXACT |
| Qwen 3 8B | perm p | 0.0002 | 0.0002 | 0.00e+00 | EXACT |
| Qwen 3 8B | Holm p | 0.0006 | 0.0006 | 0.00e+00 | EXACT |
| Qwen 3 8B | reject at 0.05 | True | True |  | EXACT |
| Gemini 3.5 Flash Lite | BA vanilla | +0.805861 | +0.805861 | 0.00e+00 | EXACT |
| Gemini 3.5 Flash Lite | BA FAJC | +0.804991 | +0.804991 | 0.00e+00 | EXACT |
| Gemini 3.5 Flash Lite | ΔBA | -0.000870 | -0.000870 | 0.00e+00 | EXACT |
| Gemini 3.5 Flash Lite | ΔBA CI low | -0.015619 | -0.015619 | 0.00e+00 | EXACT |
| Gemini 3.5 Flash Lite | ΔBA CI high | +0.013445 | +0.013445 | 0.00e+00 | EXACT |
| Gemini 3.5 Flash Lite | perm p | 0.9095 | 0.9095 | 0.00e+00 | EXACT |
| Gemini 3.5 Flash Lite | Holm p | 0.9095 | 0.9095 | 0.00e+00 | EXACT |
| Gemini 3.5 Flash Lite | reject at 0.05 | False | False |  | EXACT |
| Groq GPT-OSS 120B | BA vanilla | +0.835996 | +0.835996 | 0.00e+00 | EXACT |
| Groq GPT-OSS 120B | BA FAJC | +0.807153 | +0.807153 | 0.00e+00 | EXACT |
| Groq GPT-OSS 120B | ΔBA | -0.028844 | -0.028844 | 0.00e+00 | EXACT |
| Groq GPT-OSS 120B | ΔBA CI low | -0.049368 | -0.049368 | 0.00e+00 | EXACT |
| Groq GPT-OSS 120B | ΔBA CI high | -0.011240 | -0.011240 | 0.00e+00 | EXACT |
| Groq GPT-OSS 120B | perm p | 0.0012 | 0.0012 | 0.00e+00 | EXACT |
| Groq GPT-OSS 120B | Holm p | 0.0024 | 0.0024 | 0.00e+00 | EXACT |
| Groq GPT-OSS 120B | reject at 0.05 | True | True |  | EXACT |

## 2. Secondary families (Δ, permutation p, Holm p, decision)

| Judge | Metric | Δ independent | Δ original | p ind / orig | Holm ind / orig | Decision ind / orig | Classes |
|---|---|---:|---:|---|---|---|---|
| Qwen 3 8B | cohen_kappa | -0.068587 | -0.068587 | 0.0005 / 0.0005 | 0.0015 / 0.0015 | True / True | EXACT, EXACT, EXACT, EXACT |
| Qwen 3 8B | accuracy | -0.019970 | -0.019970 | 0.0053 / 0.0053 | 0.0159 / 0.0159 | True / True | EXACT, EXACT, EXACT, EXACT |
| Qwen 3 8B | macro_f1 | -0.034827 | -0.034827 | 0.0004 / 0.0004 | 0.0012 / 0.0012 | True / True | EXACT, EXACT, EXACT, EXACT |
| Gemini 3.5 Flash Lite | cohen_kappa | +0.017655 | +0.017655 | 0.1664 / 0.1664 | 0.1664 / 0.1664 | False / False | EXACT, EXACT, EXACT, EXACT |
| Gemini 3.5 Flash Lite | accuracy | +0.016272 | +0.016272 | 0.0117 / 0.0117 | 0.0234 / 0.0234 | True / True | EXACT, EXACT, EXACT, EXACT |
| Gemini 3.5 Flash Lite | macro_f1 | +0.011777 | +0.011777 | 0.0696 / 0.0696 | 0.0696 / 0.0696 | False / False | EXACT, EXACT, EXACT, EXACT |
| Groq GPT-OSS 120B | cohen_kappa | -0.045802 | -0.045802 | 0.0033 / 0.0033 | 0.0066 / 0.0066 | True / True | EXACT, EXACT, EXACT, EXACT |
| Groq GPT-OSS 120B | accuracy | -0.017012 | -0.017012 | 0.0155 / 0.0155 | 0.0234 / 0.0234 | True / True | EXACT, EXACT, EXACT, EXACT |
| Groq GPT-OSS 120B | macro_f1 | -0.022658 | -0.022658 | 0.0036 / 0.0036 | 0.0072 / 0.0072 | True / True | EXACT, EXACT, EXACT, EXACT |

## 3. Confusion matrices and per-class metrics

All 72 confusion cells, supports and per-class precision, recall and F1 items (3 judges × 2 systems): {'EXACT': 72}.

| Judge | System | [[TN, FP], [FN, TP]] independent | original | Class |
|---|---|---|---|---|
| Qwen 3 8B | vanilla | [[227, 139], [120, 866]] | [[227, 139], [120, 866]] | EXACT |
| Qwen 3 8B | fajc | [[196, 170], [116, 870]] | [[196, 170], [116, 870]] | EXACT |
| Gemini 3.5 Flash Lite | vanilla | [[323, 43], [267, 719]] | [[323, 43], [267, 719]] | EXACT |
| Gemini 3.5 Flash Lite | fajc | [[309, 57], [231, 755]] | [[309, 57], [231, 755]] | EXACT |
| Groq GPT-OSS 120B | vanilla | [[302, 64], [151, 835]] | [[302, 64], [151, 835]] | EXACT |
| Groq GPT-OSS 120B | fajc | [[282, 84], [154, 832]] | [[282, 84], [154, 832]] | EXACT |

## 4. Fold-level comparison

390 fold items: {'EXACT': 375, 'NOT_COMPARABLE': 15}.
- **Compared:** the n per fold and all point metrics for both systems in every judge × fold.
- **NOT_COMPARABLE (15):** fold-level ΔBA bootstrap CIs. Only the original evaluator computed them; the independent review reports fold points only, as its frozen protocol specifies.
- **Unweighted fold means:** EXACT 24.

## 5. Context-group sensitivity (736 groups), primary endpoint

| Judge | Quantity | Independent | Original | |Δ| | Frozen PASS band | Class |
|---|---|---:|---:|---:|---:|---|
| Qwen 3 8B | ΔBA | -0.040321 | -0.040321 | 0.00e+00 |  | EXACT |
| Qwen 3 8B | CI low | -0.063636 | -0.063205 | 4.31e-04 | 1.81e-03 | EXPECTED_METHOD |
| Qwen 3 8B | CI high | -0.020349 | -0.020286 | 6.24e-05 | 9.59e-04 | EXPECTED_METHOD |
| Qwen 3 8B | perm p | 0.0001 | 0.0001 | 0.00e+00 |  | EXACT |
| Gemini 3.5 Flash Lite | ΔBA | -0.000870 | -0.000870 | 0.00e+00 |  | EXACT |
| Gemini 3.5 Flash Lite | CI low | -0.015660 | -0.015632 | 2.81e-05 | 1.06e-03 | EXPECTED_METHOD |
| Gemini 3.5 Flash Lite | CI high | +0.013051 | +0.013174 | 1.23e-04 | 1.23e-03 | EXPECTED_METHOD |
| Gemini 3.5 Flash Lite | perm p | 0.9099 | 0.9081 | 1.80e-03 | 1.62e-02 | EXPECTED_METHOD |
| Groq GPT-OSS 120B | ΔBA | -0.028844 | -0.028844 | 0.00e+00 |  | EXACT |
| Groq GPT-OSS 120B | CI low | -0.048919 | -0.048417 | 5.02e-04 | 1.91e-03 | EXPECTED_METHOD |
| Groq GPT-OSS 120B | CI high | -0.011589 | -0.011018 | 5.70e-04 | 1.15e-03 | EXPECTED_METHOD |
| Groq GPT-OSS 120B | perm p | 0.0014 | 0.0020 | 6.00e-04 | 2.12e-03 | EXPECTED_METHOD |

## 6. McNemar, transitions, cross-judge summary

Clustered and exact McNemar (b, c, X², p), correctness transitions, verdict-change counts and the cross-judge mean ΔBA CI: {'EXACT': 32}.

## 7. Differences in definitions, denominators, rounding and procedure

| Topic | Independent v1.1 | Original evaluator | Effect observed |
|---|---|---|---|
| Zero-denominator ratios | NaN; replicates counted (0 occurred) | 0 (`zero_division=0`) | None: no zero denominator in any pooled, fold or replicate quantity compared |
| Holm rejection rule | adjusted p ≤ 0.05 | adjusted p < 0.05 | None: no adjusted p equals 0.05 |
| Permutation ties | |Δ*| ≥ |Δobs| − 1e-12 | |Δ*| ≥ |Δobs| − 1e-12 | Same rule. Ties concentrate in the discrete accuracy family (see Gate 1 report) |
| Bootstrap denominators | resampled row totals | resampled row totals | Exact agreement of all 108 query-cluster CI endpoints |
| Query-cluster RNG | default_rng(42); per fold 0..4 `integers(0,150,(10000,150))`; clusters ordered by (fold, query_key) | identical call sequence and cluster order | Identical draws, hence exact CI and p agreement. This verifies arithmetic, not independent Monte Carlo error (covered by the seed study) |
| Context-group cluster order | sorted by (fold, str(context_group_id)) | sorted by (fold, int(context_group_id)) | Different cluster-to-draw mapping. 8 Monte Carlo differences, all within the frozen PASS band |
| Percentile CI | numpy linear interpolation | numpy linear interpolation | None |
| Exact McNemar p | 2·BinomCDF(min(b,c)) | `scipy.stats.binomtest` | Exact agreement |
| Rounding | full float64 stored | full float64 stored | No ROUNDING_ONLY items |
| Scope differences | Kish n_eff and design effects; B = 100k; 20 seeds | fold-level ΔBA CIs; language, strata, routing and cost outputs | NOT_COMPARABLE (18); language, strata, routing and cost were outside Gate 2 |

## 8. Discrepancy classification summary

- **Exact agreement:** 717 items. These include every pooled metric, per-class metric, confusion cell, ΔBA, query-cluster CI, permutation p, Holm p and decision, McNemar result, fold point metric, and the cross-judge CI.
- **Rounding-only:** 0.
- **Expected methodological difference:** 8, all in the context-group sensitivity analysis. They come from Monte Carlo draws assigned to differently ordered clusters, and all are within the frozen PASS band.
- **Unexpected discrepancy:** 0. **Requiring investigation:** 0.
- **Not comparable or unavailable:** 18: 15 fold-level CIs (original only) and 3 Kish n_eff values (independent only).

## 9. Inputs (SHA-256)

- `experiments/runs/fajc_rag/outer_test_evaluation_v1_0/per_judge_metrics.json`: `07016367a8329cc3659288e723bde5e11330fc9c33eec556ae20e5d10028f2a0`
- `experiments/runs/fajc_rag/outer_test_evaluation_v1_0/statistical_tests.json`: `04a371c8818a38884de78d3349c145102213d2cb74a4b57a6b716ea4e487d360`
- `experiments/runs/fajc_rag/outer_test_evaluation_v1_0/fold_metrics.json`: `9bfb1677a5d2e8343a3d68b08a7b9e487272cbad1178e10298cf89c97facf780`
- `experiments/runs/research_validation_v1_0/gap2_independent_statistical_review_v1_1/run_results.json`: `da2ac72b41924bdeefec64b50df8517a077695df7ae4150ac19c5dc6981fd6e8`
- `experiments/runs/research_validation_v1_0/gap2_independent_statistical_review_v1_1/freeze_manifest_v1_1.json`: `a2dcbaaaf8555b0a0fb1afa422b753e7aed3549320d93f0d1feecdd9f6792e4c`
- `experiments/runs/research_validation_v1_0/gap2_independent_statistical_review_v1_1/independent_review_v1_1.py`: `5386b8f48ba29975f03e6d1d307d117af4fa6d2fa767c6740fb22e10b3d71742`
- `experiments/runs/research_validation_v1_0/gap2_independent_statistical_review_v1_1/comparison_report.json`: `124967c022a2e2b7aa8bba11639ae5d11c222f9449bb90edbd35058631125ba3`
- comparison script: `5df76b5e6680f39645276a376f6dafbf4ed97a50cf57f10f7ab58cb520711eb1`
