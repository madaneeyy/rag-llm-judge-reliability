# Gemini 3.5 Flash-Lite — Fold 0 Independent Audit

- Status: **PASS**
- Physical JSONL records: **298**
- Successful judgment records: **274**
- Historical failure records: **22**
- Historical run-event records: **2**
- Languages: DE, EN, ES, FR, HI
- JSONL SHA-256: `3bffbbbf8cb06b664da563074ffa6b7390bb6a04342350938ac0c88f7abc0f7b`
- JSONL bytes: **3751946**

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

The JSONL is append-only: historical failure and run-event records are preserved and are not counted as final predictions. Final completeness is determined from the 274 unique successful judgment keys.

**Scientific accuracy metrics were not computed.**
