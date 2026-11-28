# Supplementary S3: validation and reproducibility checks

Every check below was run before this manuscript was written. The manuscript-finalisation task re-ran none of them. It only read their saved outputs, whose hashes are listed in `artifact_hashes_v1_0.txt`.

| Check | Result | Artifact |
|---|---|---|
| Frozen evaluation contract written before the first outer-test metric | Contract 11:46:44 UTC; first metric run ≈11:53:05 UTC (filesystem chronology; not cryptographic) | `evaluation_contract.json`, `contract_erratum.md` |
| Evaluator integrity report | PASS, 141 / 141 checks; 3 warnings (missing standalone Qwen audit files, folds 2–4) | `data_integrity_report.json` |
| Independent Qwen vanilla audit | PASS, 1,352 records; 54 / 54 checks in each fold | `gap1_qwen_baseline_audit/aggregate_audit.json` |
| Independent re-implementation of the statistics (Gap 2 v1.1) | 743 keyed items: 717 EXACT, 8 EXPECTED_METHOD (Monte Carlo, context-group sensitivity analysis), 18 NOT_COMPARABLE, 0 UNEXPECTED, 0 INVESTIGATE | `gap2_gate2_comparison/` |
| Seed robustness | 0 Holm decision changes over 20 pre-declared seed pairs and at B = 100,000 | `gap2_gate1_independent_results/` |
| Gold-label handling | One disclosed procedural deviation (counts and a hash only; no metric) | `PROCEDURAL_DEVIATION_001_gold_label_access.md` |
| NLI extraction parity (regeneration with the pinned revision, batch 4, 4 threads) | 7,519 / 7,519 windows; max \|Δp\| = 0.0 for all three classes; regenerated parquet files byte-identical to the originals | `gate5C_memerag_parity_v1_0/parity_v1_2/` |
| Independent audit of the regenerated NLI artifacts | PASS, 123 / 123 checks | `gate5C_memerag_parity_v1_0/nli_regen_v1_2/nli_outer_test_independent_audit.json` |
| Routing replay | 1,352 / 1,352 identical, 0 flips; minimum margin to threshold 0.00022 | `gate5C_memerag_parity_v1_0/routing_parity_v1_2/` |
| NLI training-data overlap scan | No substantive MNLI/XNLI overlap; CC100 not scanned; historical weight bytes unresolved | `gap3_nli_overlap/nli_checkpoint_provenance_FINAL_REPORT.md` |
| Manuscript numbers | All table and figure values generated from `numbers_v1_0.json`, which is extracted read-only with recorded input hashes | `scripts/extract_numbers_v1_0.py`, `make_tables_v1_0.py`, `make_figures_v1_0.py` |
| Citations | Every in-text citation resolves to exactly one of the 52 references; every reference is cited (checked by the assembly script) | `scripts/assemble_manuscript_v1_0.py` |
