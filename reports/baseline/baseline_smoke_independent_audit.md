# Baseline Smoke Test — Independent Audit

- Status: **PASS**
- Experiment ID: `EXP1_1B_BASELINE_SMOKE_AUDIT`
- Successful records: **10**
- Failed records: **0**
- Expected direct API cost: **$0.00**

## Judge counts

| Judge | Calls | Languages |
|---|---:|---|
| groq_gpt_oss_120b | 5 | DE, EN, ES, FR, HI |
| gemini_3_5_flash_lite | 5 | DE, EN, ES, FR, HI |

## Metadata warning

- Legacy Gemini judge_id `gemini_3_8_flash` was present, but the recorded model is correctly `gemini-3.5-flash-lite`. This is a metadata-label issue, not a model-identity mismatch.
- The smoke JSONL does not retain the exact transmitted prompt/input, so non-leakage of gold labels cannot be independently proven from the smoke artifact alone. The smoke runner source must enforce that property for the future full-run audit.

## Integrity checks

- Structured judgment records: **PASS**
- Zero failed smoke records: **PASS**
- Exact provider/model identity: **PASS**
- Prompt version: **PASS**
- Gold-label non-leakage from stored smoke artifact: **NOT AUDITABLE**
- Raw responses preserved: **PASS**
- Usage metadata captured: **PASS**
- Tools/web/retrieval disabled: **PASS**
- Scientific accuracy claim: **NOT COMPUTED**
