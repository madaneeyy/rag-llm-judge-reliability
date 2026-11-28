# Authorisation: post hoc analyses of MEMERAG-EXT outer-test predictions (v1.0)

- **Recorded:** 2026-11-28, before any of the analyses below were computed.
- **Authorised by:** the user (sole investigator), in this conversation.

**What was proposed.** The assistant listed three post hoc analyses that use existing predictions and gold labels, with no model calls. It asked for explicit approval because these analyses read test labels in ways the frozen evaluation contract did not specify:
1. router-vs-specialist decomposition;
2. a one-directional "veto" composition rule;
3. partial oracle (precision-only) routing.

**User's reply, verbatim:** "okay lets do it"

**Scope of this approval:** the three analyses above only. It does **not** cover the Qwen matched-prompt re-run. That needs a separate protocol and a separate choice of Kaggle, laptop or skip, and the user has not yet made that choice.

**Conditions applied:**
- The frozen evaluation results, contract and artifacts are not modified.
- All outputs are written to this new directory and labelled **POST HOC / EXPLORATORY**.
- No hypothesis tests are added to any Holm family. Results are reported with 95% paired query-cluster bootstrap intervals (stratified by fold, B = 10,000, seed 42), as descriptive estimates.
- Input: `experiments/runs/fajc_rag/outer_test_evaluation_v1_0/evaluation_identity_table.parquet`, hash-checked against `paper/manuscript/submission_candidate_v1_0/supplementary/artifact_hashes_v1_0.txt`.
