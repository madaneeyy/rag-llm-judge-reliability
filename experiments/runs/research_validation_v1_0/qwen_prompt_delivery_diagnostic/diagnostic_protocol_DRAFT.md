# Qwen 3 8B prompt-delivery A/B diagnostic: protocol DRAFT v0.1

Status: **DRAFT, not frozen, not executed.** No inference has been run. Two decisions (section 2) are needed before this can be frozen.

## 1. Purpose
The independent Gap 1 audit confirmed two different ways the prompt reached Qwen:
- **Vanilla baseline:** the instruction was sent **twice**, as the system message and again at the start of the user message. All 1,352 request-body hashes reproduce only under that payload.
- **Specialists:** the instruction was sent **once**, as the system message only (587/587 records).

This diagnostic estimates how much the packaging alone changes the vanilla judge's verdicts, holding everything else fixed. It is a **diagnostic**:
- it does not replace the frozen baseline;
- it changes no outer-test result, threshold, route, prompt or contract;
- its outputs are never used to tune any component.

## 2. Decisions required (blocking)

### 2a. Which sentences
Every MEMERAG-Ext sentence is an outer-test sentence in exactly one outer fold. A fold's "development" partition is part of its outer-*training* data, which consists of other folds' outer-test sentences. Verified from `experiments/runs/fajc_rag/development/fajc_development_calibration.parquet`:
- 712 / 711 / 714 / 716 / 713 development rows per fold;
- 918 unique sentences appear as development in at least one fold;
- the dev/cal views together cover all 1,352 sentences.

So no development example is disjoint from the outer-test population. Options:

| Option | Sentences | Note |
|---|---|---|
| **A (recommended)** | Development partition of **one** outer fold, fixed in advance (fold 0: 712 sentences, all outer-test in folds 1–4) | Matches "development rows" exactly. Results are a diagnostic on sentences whose outer-test predictions already exist. Nothing is fed back. |
| B | A label-blind random subset of fold-0 development rows (e.g. 300), stratified by language only, seed 20261120 | Cheaper; wider CIs. |
| C | Sentences disjoint from MEMERAG-Ext, e.g. the original MEMERAG release (2,322 sentences) after removing any query shared with MEMERAG-Ext | The only truly disjoint option. Needs a new download, an overlap check, and acceptance of MEMERAG's different (single-annotator) labels. |

### 2b. Where to run
Both variants must run on **one host, in one session, with the same Ollama version and model digest**, in a randomised interleaved order:
- **Local host:** measured specialist latency was about 86 s per call, so option A × 2 variants is about 1,424 calls, roughly 34 h.
- **Kaggle T4:** like the original baseline, about 3 s per call, roughly 1.2 h.

The original Qwen baseline used Ollama 0.34.2, model digest `500a1f067a9f`. Any mismatch must be recorded.

## 3. Variants (identical except for message packaging)

| | System message | User message |
|---|---|---|
| **A (vanilla format)** | `SYSTEM_INSTRUCTION` | `SYSTEM_INSTRUCTION + "\n\n" + format_user_input(...)` |
| **B (specialist format)** | `SYSTEM_INSTRUCTION` | `format_user_input(...)` |

Common to both variants:
- Prompt source: `src/prompts/baseline_judge.py`, SHA-256 `ed43178d…`, prompt version `baseline-factuality-v1`. The vanilla instruction is used in both. The specialist instructions are **not** used: only the packaging changes.
- `model=qwen3:8b`, `stream=false`, `think=false`, `format=RESPONSE_SCHEMA`, `options={temperature: 0, seed: 42}`.
- Inputs: canonical question, the five passages and the candidate, with the same strip rules as the original runner.
- Expected: Variant A request bodies should hash identically to the recorded baseline `request_body_sha256` for the same sentences. This is a built-in check that the replication is exact.

## 4. Pre-registered analysis (labels used only after both variants are complete and frozen)
1. **Replication check (no labels):** compare Variant A verdicts with the recorded vanilla verdicts for the same sentences. Report the agreement rate and the discordant count. This measures how far a re-run differs from the original because of hardware or the run, not the packaging.
2. **Packaging effect (no labels):** the A-vs-B verdict agreement rate; the counts of Supported→Not Supported and Not Supported→Supported flips; the query-clustered bootstrap CI of the flip rate.
3. **Packaging effect on accuracy (labels):** ΔBA, Δκ and Δaccuracy (B − A) on the chosen sentences, using the same metric definitions as the frozen contract. Query-clustered bootstrap (B = 10,000, seed 42). Paired within-query permutation test (B = 10,000, seed 43). One family, no Holm, because this is a single-judge diagnostic. Also report the result by language.
4. **Interpretation rule (fixed in advance):** the result describes how sensitive Qwen's vanilla verdicts are to instruction duplication on these sentences. It must **not** be used to adjust or re-score the outer-test FAJC-RAG comparison. At most, the paper reports it as a bound on how much of the Qwen ΔBA could plausibly come from packaging.

## 5. Integrity
- New output directory only (`qwen_prompt_delivery_diagnostic/`). Append-only JSONL with success and failure records, and request-body hashes per record.
- No gold-label column is loaded during inference.
- A protocol and script hash freeze precedes the run. A preflight checks the Variant A request-body hashes against the recorded baseline before any full run.

## 6. Not yet done
- No script written. No subset drawn. No inference.
- Waiting for decisions 2a and 2b.
