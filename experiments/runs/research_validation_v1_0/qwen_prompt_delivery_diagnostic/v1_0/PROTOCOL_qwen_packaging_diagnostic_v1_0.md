# Qwen3-8B prompt-packaging diagnostic: protocol v1.0

- **Status:** FROZEN ON USER APPROVAL. This protocol takes effect once the user replies "approve protocol". It supersedes `../diagnostic_protocol_DRAFT.md` (kept unchanged) and resolves that draft's decisions 2a and 2b.
- **Approval record:** the user replied "approve protocol" on 2026-11-28. The Kaggle run had already been executed with the unchanged files described here, and the approval was given before any labels were loaded.
- **Authorisation:** the user chose a Kaggle re-run in this conversation on 2026-11-28 ("Lets do the qwen re run on kaggle and then we will rewrite the paper", followed by "prepare what private dataset that I need to upload").

## 1. Purpose
The frozen Qwen3-8B comparison mixes two changes, which this diagnostic separates:
- **The vanilla baseline sent the instruction twice:** once as the system message and again at the start of the user message.
- **The specialists sent it once.**

The diagnostic measures how much the duplication alone changes Qwen's vanilla verdicts. It then recomputes ΔBA with matched (single-instruction) packaging. It is a **diagnostic**: no frozen result, contract, route, threshold or prompt changes. It is reported separately and labelled as a diagnostic.

## 2. Decisions (resolving the draft)
- **2a. Sentences:** all 1,352 MEMERAG-EXT outer-test sentences. The draft's development-only options were designed for prompt development, which is not the goal here. The goal is to re-estimate the frozen contrast with matched packaging, which requires the outer-test sentences.
- **2b. Host:** a single Kaggle notebook session on a T4 GPU, matching the original baseline's host type (Kaggle T4, Ollama 0.34.2). Both variants run in the same session, interleaved.

## 3. Variants (byte-level request bodies, built locally before upload)

| Variant | System message | User message |
|---|---|---|
| **A (original vanilla packaging)** | `SYSTEM_INSTRUCTION` | `SYSTEM_INSTRUCTION + "\n\n" + format_user_input(...)`, i.e. the recorded `exact_prompt` |
| **B (matched to specialists)** | `SYSTEM_INSTRUCTION` | `format_user_input(...)` |

Settings common to both variants:
- `model=qwen3:8b`, `stream=false`, `think=false`;
- `format=RESPONSE_SCHEMA` (`src/prompts/baseline_judge.py`, SHA-256 `ed43178d…`);
- `options={temperature: 0, seed: 42}`;
- the body is serialised as `json.dumps(payload, ensure_ascii=False, separators=(",", ":"))`.

These are exactly the original runner's settings (`scripts/16_run_qwen_baseline_hardened.py`, SHA-256 `c7ccb046…`).

**Built-in replication check:** every Variant A body must hash to the `input.request_body_sha256` recorded in the original baseline records. The builder refuses to write the file otherwise.

## 4. Execution rules
- **Model:** Ollama 0.34.2 and `qwen3:8b`. The pulled model digest must start with `500a1f067a9f`; if it does not, the run stops and reports the digest, with no substitution.
- **Call order:** sentence order is a seeded permutation (seed 20261128). Within each sentence, the variant order is a seeded coin flip. The two calls for a sentence are adjacent.
- **Retries:** up to 3 attempts per call, with a 2 s backoff and a 180 s timeout, as in the original runner.
- **Valid response:** JSON with exactly `verdict` ∈ {Supported, Not Supported} and a non-empty `rationale`.
- **Logging:** every attempt, success or failure, is logged append-only, with latency, usage, the raw response and the request-body SHA-256 (rechecked before sending).
- **Labels:** no gold labels are uploaded to Kaggle. The input file contains only the request bodies and identity keys.

## 5. Analysis (gold labels used only after both variants are complete and verified)
1. **Completeness:** exactly one valid verdict per (sentence, variant): 2,704 in total.
2. **Replication (no labels):** agreement of Variant A with the original vanilla verdicts. This measures re-run noise.
3. **Packaging effect (no labels):** Variant A vs Variant B agreement, plus flip counts in each direction.
4. **Matched-packaging ΔBA (labels):**
   - FAJC_B = the original frozen specialist verdict on routed sentences and the Variant B verdict on NONE sentences, compared with vanilla = Variant B;
   - ΔBA_B = BA(FAJC_B) − BA(B);
   - the same computation for Variant A, as the same-run reference.

   Uncertainty: 95% paired query-cluster bootstrap, stratified by fold (B = 10,000, seed 42). No tests, no Holm family.
5. **Interpretation rule (fixed now):**
   - if ΔBA_B remains clearly negative, the Qwen decrease is not explained by packaging;
   - if ΔBA_B is near zero, the frozen Qwen result is attributed largely to packaging, and the paper must say so.

   Either way the frozen primary result stays as reported. The diagnostic is added alongside it.

## 6. Disclosed limitations
- The specialists' verdicts come from the original local run (a different host, Ollama version not recorded). They are not re-run here, so a host difference remains between the vanilla and specialist arms.
- Ollama's GPU outputs are not guaranteed to be bit-identical across sessions. Replication analysis 2 quantifies this.
