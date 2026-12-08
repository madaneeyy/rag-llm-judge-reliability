# FAJC-RAG v1.2 — Calibration-policy amendment

**Experiment:** `EXP3_FAJC_NLI_ROUTER_V1_2`  
**Stage:** Fit development-only per-fold routers and select per-fold routing thresholds on calibration data.  
**Status:** New, separate implementation; does not overwrite v1.1 or the NLI feature artifacts.

## Why this stage advances

The already completed five-fold query-grouped development comparison reported the following unweighted means across the five outer-fold development partitions:

- NLI features: balanced accuracy 0.498, macro-F1 0.425, ANI recall 0.601, CON recall 0.284, NONE recall 0.610, ANI-vs-NONE ROC-AUC 0.716.
- Existing candidate-preserving embeddings: balanced accuracy 0.303, macro-F1 0.280, ANI recall 0.290, CON recall 0.153, NONE recall 0.466, ANI-vs-NONE ROC-AUC 0.493.
- TF-IDF: balanced accuracy 0.333, macro-F1 0.299, ANI recall 0.015, CON recall 0.000, NONE recall 0.983, ANI-vs-NONE ROC-AUC 0.509.

This is promising development-only evidence, not final held-out performance.

## Frozen procedure

1. Verify the full NLI feature table's hash and the independent feature audit (`PASS`).
2. For each existing outer evaluation fold, fit LogisticRegression with the settings in the frozen v1.1 training manifest using only that fold's development rows and the 15 fixed NLI aggregate features.
3. Score that fold's calibration records with the fitted classifier. No fitting or feature selection uses calibration records.
4. Reuse the exact v1.1 special-route policy and threshold grid (0.34 through 0.95 inclusive, step 0.01). A row routes to ANI or CON when `max(P(ANI), P(CON)) >= threshold`, choosing the higher-scoring specialist; otherwise it routes to NONE.
5. Select the threshold on calibration only with the existing lexicographic objective: (i) maximize three-class balanced accuracy; (ii) maximize three-class macro-F1; (iii) minimize special-route rate; (iv) maximize threshold.
6. Persist per-fold fitted packages, full candidate tables, calibration predictions, frozen routing policies, hashes, counts and a manifest in the separate output directory.
7. The independent auditor refits from development rows, reproduces calibration probabilities and threshold metrics, and checks artifacts/hashes/policy and zero query overlap between development and calibration.

## Leakage and interpretation safeguards

- Model fitting uses only the applicable fold's development partition.
- Calibration labels are used only for threshold selection, never for classifier fitting or feature selection.
- The extraction feature table contains no gold labels or router target labels.
- No outer-test artifact, label, or prediction is loaded.
- Calibration selection metrics are optimized on the same calibration set and therefore are **not unbiased final performance estimates**.
- A successful calibration audit freezes the policy for the subsequent held-out system evaluation; it does not itself demonstrate final efficacy.
- Existing v1.1 outputs, the full NLI feature table, and development CV artifacts are preserved.
