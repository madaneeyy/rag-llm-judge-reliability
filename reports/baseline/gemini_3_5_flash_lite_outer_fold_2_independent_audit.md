# Gemini 3.5 Flash-Lite — Fold 2 Independent Audit

- Status: **PASS**
- Physical JSONL records: **271**
- Successful judgment records: **271**
- Historical failure records: **0**
- Historical run-event records: **0**
- Languages: DE, EN, ES, FR, HI
- JSONL SHA-256: `3ce152b7a29769fbf6b44e1f258f1e1f09bde93d35043d191d549f234bf6e961`
- JSONL bytes: **3653037**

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
