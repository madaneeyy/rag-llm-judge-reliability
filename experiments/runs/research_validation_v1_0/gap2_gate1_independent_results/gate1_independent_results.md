# Gap 2 Gate 1: independent statistical analysis results (v1.1)

Generated 2026-11-20T16:04:30+00:00 by `summarise_gate1_v1_1.py`. The summary was built from the independent implementation's `run_results.json` only. **No comparison with the original evaluation was made**, because that is Gate 2 and is not authorised.

## Execution metadata

| Item | Value |
|---|---|
| Freeze verification before run | `--verify-freeze`: 0 problems (all hashes, 32 source inputs, identity hash) |
| Command | `independent_review_v1_1.py --run --approved-by-user` |
| Started / finished (UTC) | 2026-11-20T16:02:20Z / 2026-11-20T16:02:45Z |
| Script SHA-256 | `5386b8f48ba29975f03e6d1d307d117af4fa6d2fa767c6740fb22e10b3d71742` |
| Freeze manifest SHA-256 | `a2dcbaaaf8555b0a0fb1afa422b753e7aed3549320d93f0d1feecdd9f6792e4c` |
| Identity table SHA-256 (rebuilt, equals frozen) | `cc689c151fb69d8fe8a19ecb812e7f138939dfbde0133e31bc4ffe98608aaf6c` |
| run_results.json SHA-256 | `da2ac72b41924bdeefec64b50df8517a077695df7ae4150ac19c5dc6981fd6e8` |
| Environment | python 3.13.1, numpy 2.5.3, pandas 3.0.6, scipy 1.18.1, platform Windows-11-10.0.26200-SP0 |
| Population | 1352 sentences per judge; 750 query clusters (150 per fold); 736 context groups |
| Seeds / replicates | contract: bootstrap 42, permutation 43, B = 10,000. Large: B = 100,000, same seeds. Extra: 20 pre-declared pairs (1001–1020 / 2001–2020), B = 10,000 |
| Prior deviation | PROCEDURAL_DEVIATION_001 is retained (`experiments/runs/research_validation_v1_0/gap2_independent_statistical_review/PROCEDURAL_DEVIATION_001_gold_label_access.md`, SHA-256 `fea48915207cf2f4a03216bc7adc4e1db9e0af172d1683dfdb6873064ac553c0`) |

## 1. Primary endpoint: ΔBA (FAJC-RAG − vanilla), Holm across 3 judges

| Judge | BA vanilla [95% CI] | BA FAJC [95% CI] | ΔBA | ΔBA 95% CI (B=10k) | perm p (B=10k) | Holm p | Reject at 0.05 | ΔBA CI (B=100k) | perm p (B=100k) | Holm p (B=100k) |
|---|---|---|---:|---|---:|---:|---|---|---:|---:|
| Qwen 3 8B | 0.749 [0.706, 0.789] | 0.709 [0.658, 0.759] | **-0.0403** | [-0.064, -0.021] | 0.0002 | 0.0006 | yes | [-0.064, -0.021] | <0.0001 | <0.0001 |
| Gemini 3.5 Flash Lite | 0.806 [0.777, 0.831] | 0.805 [0.774, 0.833] | **-0.0009** | [-0.016, +0.013] | 0.9095 | 0.9095 | no | [-0.016, +0.013] | 0.9074 | 0.9074 |
| Groq GPT-OSS 120B | 0.836 [0.804, 0.864] | 0.807 [0.770, 0.841] | **-0.0288** | [-0.049, -0.011] | 0.0012 | 0.0024 | yes | [-0.049, -0.011] | 0.0018 | 0.0035 |

## 2. Secondary families (each Holm across 3 judges; contract settings)

| Metric | Judge | vanilla | FAJC | Δ | Δ 95% CI | perm p | Holm p | Reject |
|---|---|---:|---:|---:|---|---:|---:|---|
| cohen_kappa | Qwen 3 8B | 0.507 | 0.438 | -0.0686 | [-0.114, -0.031] | 0.0005 | 0.0015 | yes |
| cohen_kappa | Gemini 3.5 Flash Lite | 0.513 | 0.531 | +0.0177 | [-0.007, +0.043] | 0.1664 | 0.1664 | no |
| cohen_kappa | Groq GPT-OSS 120B | 0.625 | 0.579 | -0.0458 | [-0.080, -0.014] | 0.0033 | 0.0066 | yes |
| accuracy | Qwen 3 8B | 0.808 | 0.788 | -0.0200 | [-0.035, -0.007] | 0.0053 | 0.0159 | yes |
| accuracy | Gemini 3.5 Flash Lite | 0.771 | 0.787 | +0.0163 | [+0.004, +0.029] | 0.0117 | 0.0234 | yes |
| accuracy | Groq GPT-OSS 120B | 0.841 | 0.824 | -0.0170 | [-0.030, -0.004] | 0.0155 | 0.0234 | yes |
| macro_f1 | Qwen 3 8B | 0.753 | 0.719 | -0.0348 | [-0.058, -0.016] | 0.0004 | 0.0012 | yes |
| macro_f1 | Gemini 3.5 Flash Lite | 0.749 | 0.761 | +0.0118 | [-0.001, +0.025] | 0.0696 | 0.0696 | no |
| macro_f1 | Groq GPT-OSS 120B | 0.812 | 0.789 | -0.0227 | [-0.040, -0.007] | 0.0036 | 0.0072 | yes |

## 3. Per-class metrics and confusion matrices (pooled, n = 1,352)

| Judge | System | NS precision | NS recall | NS F1 | S precision | S recall | S F1 | Confusion [[TN, FP], [FN, TP]] (rows = gold NS, S) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Qwen 3 8B | vanilla | 0.654 | 0.620 | 0.637 | 0.862 | 0.878 | 0.870 | [[227, 139], [120, 866]] |
| Qwen 3 8B | fajc | 0.628 | 0.536 | 0.578 | 0.837 | 0.882 | 0.859 | [[196, 170], [116, 870]] |
| Gemini 3.5 Flash Lite | vanilla | 0.547 | 0.883 | 0.676 | 0.944 | 0.729 | 0.823 | [[323, 43], [267, 719]] |
| Gemini 3.5 Flash Lite | fajc | 0.572 | 0.844 | 0.682 | 0.930 | 0.766 | 0.840 | [[309, 57], [231, 755]] |
| Groq GPT-OSS 120B | vanilla | 0.667 | 0.825 | 0.737 | 0.929 | 0.847 | 0.886 | [[302, 64], [151, 835]] |
| Groq GPT-OSS 120B | fajc | 0.647 | 0.770 | 0.703 | 0.908 | 0.844 | 0.875 | [[282, 84], [154, 832]] |

Supports: Not Supported 366, Supported 986.

## 4. Fold-level balanced accuracy and unweighted fold means

| Judge | Fold | n | BA vanilla | BA FAJC | ΔBA |
|---|---:|---:|---:|---:|---:|
| Qwen 3 8B | 0 | 274 | 0.753 | 0.704 | -0.0490 |
| Qwen 3 8B | 1 | 277 | 0.787 | 0.771 | -0.0155 |
| Qwen 3 8B | 2 | 271 | 0.747 | 0.679 | -0.0686 |
| Qwen 3 8B | 3 | 261 | 0.684 | 0.666 | -0.0175 |
| Qwen 3 8B | 4 | 269 | 0.753 | 0.693 | -0.0599 |
| Gemini 3.5 Flash Lite | 0 | 274 | 0.813 | 0.817 | +0.0047 |
| Gemini 3.5 Flash Lite | 1 | 277 | 0.848 | 0.842 | -0.0067 |
| Gemini 3.5 Flash Lite | 2 | 271 | 0.771 | 0.789 | +0.0172 |
| Gemini 3.5 Flash Lite | 3 | 261 | 0.792 | 0.771 | -0.0209 |
| Gemini 3.5 Flash Lite | 4 | 269 | 0.785 | 0.786 | +0.0007 |
| Groq GPT-OSS 120B | 0 | 274 | 0.844 | 0.824 | -0.0196 |
| Groq GPT-OSS 120B | 1 | 277 | 0.876 | 0.842 | -0.0341 |
| Groq GPT-OSS 120B | 2 | 271 | 0.828 | 0.791 | -0.0368 |
| Groq GPT-OSS 120B | 3 | 261 | 0.800 | 0.734 | -0.0667 |
| Groq GPT-OSS 120B | 4 | 269 | 0.812 | 0.816 | +0.0043 |

Unweighted mean of fold BA, reported for reference only (the pooled values are the endpoint):

- Qwen 3 8B: vanilla 0.745, FAJC 0.703
- Gemini 3.5 Flash Lite: vanilla 0.802, FAJC 0.801
- Groq GPT-OSS 120B: vanilla 0.832, FAJC 0.801

## 5. Sensitivity analysis: context-group clusters (736), primary endpoint

| Judge | ΔBA 95% CI (B=10k) | perm p | Holm p (descriptive) |
|---|---|---:|---:|
| Qwen 3 8B | [-0.064, -0.020] | <0.0001 | 0.0003 |
| Gemini 3.5 Flash Lite | [-0.016, +0.013] | 0.9099 | 0.9099 |
| Groq GPT-OSS 120B | [-0.049, -0.012] | 0.0014 | 0.0028 |

## 6. McNemar tests, prediction transitions and effective sample size

| Judge | b (vanilla correct, FAJC wrong) | c (vanilla wrong, FAJC correct) | Clustered McNemar X² (query) | p | Exact sentence-level p (diagnostic) | Verdict changes | Kish n_eff | DEFF (paired Δacc) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen 3 8B | 42 | 15 | 7.839 | 0.0051 | 0.0005 | 57 | 314.3 | 1.599 |
| Gemini 3.5 Flash Lite | 24 | 46 | 6.541 | 0.0105 | 0.0115 | 70 | 314.3 | 1.063 |
| Groq GPT-OSS 120B | 51 | 28 | 6.224 | 0.0126 | 0.0128 | 79 | 314.3 | 1.067 |

The exact sentence-level McNemar test assumes independent sentences, which query clustering violates. It is reported as a diagnostic only.

**Cross-judge summary (descriptive only):** mean ΔBA across the 3 judges, with a 95% CI from the joint cluster bootstrap: [-0.036, -0.012]. This is not a pooled test.

## 7. Monte Carlo stability

- Holm decision changes across the 20 extra seeds: **0**. At B = 100,000: **0**. Any change: **False**.
- Primary-family permutation p-values and ΔBA CI endpoints across seeds:

| Quantity | Contract (seed 42/43) | B = 100k | Extra seeds min–max | SD across seeds | Binomial MC SE (B=10k) |
|---|---:|---:|---|---:|---:|
| `p_perm_query/balanced_accuracy/local_qwen3_8b` | 0.00020 | 0.00002 | 0.00010–0.00020 | 0.00004 | 0.00014 |
| `p_perm_query/balanced_accuracy/gemini_3_5_flash_lite` | 0.90951 | 0.90744 | 0.90311–0.91441 | 0.00281 | 0.00287 |
| `p_perm_query/balanced_accuracy/groq_gpt_oss_120b` | 0.00120 | 0.00176 | 0.00110–0.00250 | 0.00036 | 0.00035 |
| `holm_adj_query/balanced_accuracy/local_qwen3_8b` | 0.00060 | 0.00006 | 0.00030–0.00060 | 0.00011 | — |
| `holm_adj_query/balanced_accuracy/gemini_3_5_flash_lite` | 0.90951 | 0.90744 | 0.90311–0.91441 | 0.00281 | — |
| `holm_adj_query/balanced_accuracy/groq_gpt_oss_120b` | 0.00240 | 0.00352 | 0.00220–0.00500 | 0.00071 | — |
| `ci_query/balanced_accuracy/local_qwen3_8b/delta_ci/lo` | -0.06376 | -0.06362 | -0.06404–-0.06286 | 0.00035 | — |
| `ci_query/balanced_accuracy/local_qwen3_8b/delta_ci/hi` | -0.02066 | -0.02087 | -0.02095–-0.02026 | 0.00020 | — |
| `ci_query/balanced_accuracy/gemini_3_5_flash_lite/delta_ci/lo` | -0.01562 | -0.01574 | -0.01605–-0.01539 | 0.00017 | — |
| `ci_query/balanced_accuracy/gemini_3_5_flash_lite/delta_ci/hi` | 0.01344 | 0.01302 | 0.01249–0.01343 | 0.00023 | — |
| `ci_query/balanced_accuracy/groq_gpt_oss_120b/delta_ci/lo` | -0.04937 | -0.04917 | -0.04987–-0.04846 | 0.00032 | — |
| `ci_query/balanced_accuracy/groq_gpt_oss_120b/delta_ci/hi` | -0.01124 | -0.01106 | -0.01169–-0.01075 | 0.00028 | — |
| `p_perm_context/balanced_accuracy/local_qwen3_8b` | 0.00010 | 0.00002 | 0.00010–0.00020 | 0.00005 | 0.00010 |
| `p_perm_context/balanced_accuracy/gemini_3_5_flash_lite` | 0.90991 | 0.90930 | 0.90301–0.91391 | 0.00296 | 0.00286 |
| `p_perm_context/balanced_accuracy/groq_gpt_oss_120b` | 0.00140 | 0.00144 | 0.00050–0.00240 | 0.00040 | 0.00037 |

- Non-finite bootstrap or permutation replicates across all 22 runs: **0**.
- Permutation replicates within the 1e-12 tie band across all runs: **5424**. These count as at least as extreme (frozen rule, conservative).
- Where the ties fall, contract (B = 10k) and B = 100k runs. The p-value with ties excluded is shown **for information only**; the frozen rule is not changed:

| Run | Test | Family | Judge | Ties | p (frozen, ties counted) | p if ties excluded |
|---|---|---|---|---:|---:|---:|
| B=10k | query | accuracy | Qwen 3 8B | 32 | 0.0053 | 0.0021 |
| B=10k | query | accuracy | Gemini 3.5 Flash Lite | 58 | 0.0117 | 0.0059 |
| B=10k | query | accuracy | Groq GPT-OSS 120B | 78 | 0.0155 | 0.0077 |
| B=10k | context_group | balanced_accuracy | Groq GPT-OSS 120B | 2 | 0.0014 | 0.0012 |
| B=100k | query | balanced_accuracy | Groq GPT-OSS 120B | 11 | 0.0018 | 0.0016 |
| B=100k | query | cohen_kappa | Groq GPT-OSS 120B | 11 | 0.0047 | 0.0046 |
| B=100k | query | accuracy | Qwen 3 8B | 279 | 0.0048 | 0.0020 |
| B=100k | query | accuracy | Gemini 3.5 Flash Lite | 639 | 0.0125 | 0.0061 |
| B=100k | query | accuracy | Groq GPT-OSS 120B | 750 | 0.0161 | 0.0086 |
| B=100k | query | macro_f1 | Groq GPT-OSS 120B | 11 | 0.0051 | 0.0050 |
| B=100k | context_group | balanced_accuracy | Groq GPT-OSS 120B | 16 | 0.0014 | 0.0013 |

  The ties fall almost entirely in the discrete **accuracy** family, where Δaccuracy moves in steps of 1/1,352. Counting them roughly doubles those p-values but changes no Holm decision. Ties are negligible for the primary ΔBA endpoint.
- |contract p − B = 100k p| / binomial SE for primary ΔBA: Qwen 3 8B 1.27; Gemini 3.5 Flash Lite 0.72; Groq GPT-OSS 120B 1.62.

## 8. Discrepancies and inconclusive items (internal to this run)

- No Holm decision differs between the contract seeds, the 20 extra seeds and B = 100,000 (see §7).
- Comparison with the original evaluation has **not** been performed (Gate 2). No agreement or disagreement is claimed here.

## 9. Files

- `experiments/runs/research_validation_v1_0/gap2_independent_statistical_review_v1_1/run_results.json`: SHA-256 `da2ac72b41924bdeefec64b50df8517a077695df7ae4150ac19c5dc6981fd6e8`
- `experiments/runs/research_validation_v1_0/gap2_independent_statistical_review_v1_1/freeze_manifest_v1_1.json`: SHA-256 `a2dcbaaaf8555b0a0fb1afa422b753e7aed3549320d93f0d1feecdd9f6792e4c`
