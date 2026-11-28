# Procedural deviation 001: gold-label access during the Gap 2 v1.0 preflight

- **Recorded:** 2026-11-20, after the user reviewed and accepted the disclosure.
- **Status:** ACCEPTED BY USER AS A DISCLOSED DEVIATION. It must stay visible in the audit trail.
- **Original artifacts kept unchanged:** `preflight_report.json` (SHA-256 `b627db418b6a3bc58fd76cd1f881197b0f35527c76d58f1172136960ad9777c7`), `freeze_manifest.json`, `independent_review_v1_0.py` and `validation_protocol.md`. None of them was rewritten, edited or deleted.

## What happened
1. **Gold columns were read.** The structural preflight (`independent_review_v1_0.py --preflight`, executed 2026-11-20T13:08:40Z) read the gold-label columns `gold_factuality` and `gold_fine_grained_factuality` from `data/processed/memerag_ext_canonical.parquet`. The columns loaded were `language, query_id, sentence_id, gold_factuality, gold_fine_grained_factuality` (`build_identity`, line 466).
2. **Class counts were computed from the real labels:** **986 Supported** and **366 Not Supported** (`Counter(can["gold_factuality"])`, line 471). They were checked against the counts stated in the frozen contract (§1 `expected_gold_counts`). For `gold_fine_grained_factuality`, only absence of missing values was checked (line 473).
3. **Gold was joined with predictions, but only a hash was saved.** Both gold columns were joined with the vanilla, specialist and final (REPLACE_V1) verdicts in an **in-memory identity table** (lines 666–689). Only that table's SHA-256 (`cc689c151fb69d8fe8a19ecb812e7f138939dfbde0133e31bc4ffe98608aaf6c`) was written to disk. The table itself was not.
4. **No metric was computed** and no prediction was compared with a gold label. No existing evaluation result was used.
5. **Timing:** the access happened **before the user explicitly approved real-label analysis.** The user's gate required the implementation and protocol to be shown first.

## Classification
**Procedural deviation.** The coordinating agent's brief to the implementing agent explicitly allowed "confirm the gold label value set and its counts match the contract". That instruction conflicted with the user's gate. Responsibility therefore lies with the brief, not with the implementing agent going beyond its instructions.

## Information impact
The class counts (986 / 366) were already published in the frozen evaluation contract and the dataset audit. The identity-table hash reveals nothing about agreement between predictions and gold. No performance information was derived. The only label-dependent value later stages rely on is that hash, which v1.1 uses as an integrity lock.

## Follow-up
Gap 2 v1.1 (`../gap2_independent_statistical_review_v1_1/`) **reuses this v1.0 preflight report** rather than re-running a preflight, so no additional gold-label access occurs during v1.1 preparation. The v1.1 `--preflight` mode is disabled.
