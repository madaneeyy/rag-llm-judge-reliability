# FAJC-RAG Router v1.2 — Method Amendment (Pre-Evaluation)

**Status:** Proposed, development-only representation amendment. Not an outer-test result.

## Why v1.2 is being tested

The v1.1 candidate-preserving multilingual embedding router failed its query-grouped development CV check: mean ANI-vs-NONE out-of-fold ROC-AUC was 0.493 across the five outer-fold development partitions. The TF-IDF comparison also failed to produce useful specialist routing, predicting NONE almost exclusively. These results are preserved and are not overwritten.

The v1.2 hypothesis is that a feature representation explicitly modelling the relation between a candidate statement and each retrieved evidence passage may carry a more useful factuality signal than pooled representations of the full question/candidate/context or lexical TF-IDF.

## Frozen NLI checkpoint

- Repository: `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`
- Revision: `8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c`
- Model weights: safetensors only; run on CPU in FP32 for this protocol.
- The script obtains the model's actual `id2label` at load time and fails closed unless it can unambiguously map all three classes: entailment, neutral, contradiction.
- This model is pretrained/fine-tuned externally for multilingual NLI; it is not fine-tuned on the FAJC dataset. Potential overlap between the pretrained model's upstream training data and this benchmark has not been independently audited.

## Feature extraction specification

For each unique sentence identity in the frozen DEV/CAL-only source artifact:

1. Parse exactly five supplied context passages.
2. Use a context-passage window as the NLI **premise** and the complete candidate sentence as the **hypothesis**. The retrieval query is not inserted into the NLI premise.
3. Use a maximum of 512 model input positions. Context windows target 320 tokenizer tokens with 64-token overlap, reduced when required to preserve the complete hypothesis and special tokens. No silent truncation is allowed. Every tokenized passage-content position must be covered by at least one window.
4. Store entailment, neutral, and contradiction probabilities for each premise/hypothesis window.
5. Within each context passage, compute the maximum window probability for each NLI class.
6. Across the five passage-level maxima, compute five fixed features per NLI class: maximum, arithmetic mean, top-two mean, minimum, and population standard deviation. This gives 15 predefined model features.

The feature artifact contains identity metadata and numerical NLI features, but no gold factuality/router labels. The extraction script does not use gold labels to generate features, choose features, or fit the NLI model.

## Router and development evaluation

- Router targets retain the existing mapping: ANI=0, CON=1, NONE=2.
- Router: logistic regression with existing frozen v1.1 settings (`C=1`, `lbfgs`, `max_iter=2000`, `class_weight=balanced`, seed 42).
- Development diagnostic: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by `query_id`, run independently inside each existing outer-fold development partition.
- No threshold tuning in this development CV. Compare NLI features, the existing dense embeddings, and TF-IDF on identical inner splits; TF-IDF vocabulary is fitted only on each inner training split.
- Report balanced accuracy, macro-F1, per-class recall, ANI-vs-NONE ROC-AUC, ANI one-vs-rest ROC-AUC, and ANI average precision.
- The calibration partition remains reserved for the already specified calibration/threshold role after a development-stage review. Calibration is not used to train the CV routers, select NLI features, or tune NLI hyperparameters.
- Do not run outer-test inference until the representation and routing policy are reviewed, any planned amendments are documented, and the complete policy is frozen.

## Integrity and output controls

- Expected source artifact SHA-256: `a9269f7d7071dd3ee3b3d7e919d29d7ff8df6e18f8db435629ce8c64f9714511`.
- Feature output: `experiments/runs/fajc_rag/router_v1_2_nli/`.
- Smoke test output is separate: `experiments/runs/fajc_rag/router_v1_2_nli_smoke/` and must never be used for evaluation.
- Feature extraction, independent auditing, and development CV each have separate scripts and manifests.
- The scripts refuse to overwrite non-empty output directories. v1.1 artifacts remain unchanged.

## Interpretation limits

Strong NLI features or improved CV metrics would support continuing development, not prove the full FAJC system improves held-out factuality judgments. Weak results would be useful negative evidence. The NLI model's multilingual coverage does not guarantee equal performance across all five benchmark languages, and query-level results must be assessed with their uncertainty and sample sizes.
