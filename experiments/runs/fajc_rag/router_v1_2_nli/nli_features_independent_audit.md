# FAJC v1.2 NLI Feature Independent Audit

- Status: **PASS**
- Mode: `full`
- Source unique records: 1352
- Feature rows: 1352
- Passage rows: 6760
- NLI window rows: 7519
- Exact pinned model revision verified against manifest.
- Source artifact and output SHA-256 hashes verified.
- Each record has exactly five passage rows.
- Context token coverage and character/token offset correspondence independently checked.
- Premise/candidate hashes and pair token counts independently rechecked.
- Feature aggregation independently recomputed from passage scores.
- Gold labels were not included in or used for NLI feature extraction.
- Outer-test artifact, labels, and predictions were not loaded or used.
