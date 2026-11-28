# Gemini 3.5 Flash-Lite — Fold 1 Independent Audit

- Status: **PASS**
- Physical JSONL records: **301**
- Successful judgment records: **277**
- Historical failure records: **24**
- Historical run-event records: **0**
- Languages: DE, EN, ES, FR, HI
- JSONL SHA-256: `018c00f8464ee527abae1ea5ae8d0db0ddebc180e38eac634d155c337bac99fc`
- JSONL bytes: **3917899**

## Checks

- manifest: **PASS**
- jsonl_structure_and_identity: **PASS**
- frozen_fold_key_match: **PASS**
- input_replay: **PASS**
- prompt_reconstruction: **PASS**
- prompt_hashes: **PASS**
- context_hashes: **PASS**
- gold_field_absence_in_artifact: **PASS**
- scientific_metrics: **NOT_COMPUTED**

## Limitation

Artifact-level check passed: no gold-derived fields are stored in the judgment records, and the manifest records gold_labels_loaded_by_runner=false and gold_labels_sent_to_provider=false. This does not cryptographically prove provider-side request contents beyond the runner's recorded prompt/input.

The JSONL is append-only: historical failure and run-event records are preserved and are not counted as final predictions. Final completeness is determined from the 277 unique successful judgment keys.

**Scientific accuracy metrics were not computed.**
