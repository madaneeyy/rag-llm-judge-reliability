# Post hoc analyses (v1.0): router vs specialist, veto rule, precision-oracle routing

**POST HOC / EXPLORATORY.** Authorised by the user on 2026-11-28 (`POSTHOC_AUTHORISATION_v1_0.md`). These analyses are not part of the frozen contract: there are no hypothesis tests and no Holm family. The intervals are 95% paired query-cluster bootstrap intervals, with clusters resampled within outer folds (B = 10,000, seed 42). The input is the frozen identity table (hash-checked; REPLACE_V1 recomputed and matched). Script: `posthoc_analyses_v1_0.py`. Raw output: `posthoc_results_v1_0.json`.

## A. Did the specialists help when the router was right?
"Correctly routed failures" are human *Adds new information* sentences sent to ANI (146) plus human *Contradiction* sentences sent to CON (14), so n = 160. All are human Not Supported, so "correct" means predicting Not Supported.

| Judge | Correct, vanilla | Correct, specialist | Δ [95% CI] | Specialist fixed / broke |
|---|---:|---:|---|---|
| Qwen3-8B | 0.662 | 0.512 | −0.150 [−0.226, −0.077] | 0 / 24 |
| Gemini 3.5 Flash-Lite | 0.906 | 0.863 | −0.044 [−0.076, −0.016] | 0 / 7 |
| GPT-OSS-120B | 0.875 | 0.812 | −0.062 [−0.122, −0.013] | 3 / 13 |

**Even when the router identified the failure type correctly, the specialist was less accurate than the vanilla prompt for every judge.** It almost never turned a missed failure into a catch: 0, 0 and 3 sentences. It turned 24, 7 and 13 caught failures into misses.

## B. What happened on false special routes (human target NONE, n = 381)?

| Judge | Correct, vanilla | Correct, specialist | Δ [95% CI] |
|---|---:|---:|---|
| Qwen3-8B | 0.787 | 0.795 | +0.008 [−0.020, +0.036] |
| Gemini 3.5 Flash-Lite | 0.643 | 0.735 | **+0.092 [+0.055, +0.131]** |
| GPT-OSS-120B | 0.766 | 0.743 | −0.024 [−0.062, +0.015] |

Gemini's gains came from **routing errors**. The specialist re-accepted Supported sentences that the strict vanilla Gemini had rejected. That is a leniency correction, not failure detection.

## C. Alternative compositions: ΔBA versus vanilla (n = 1,352 per judge)

| Judge | REPLACE_V1 (frozen) | Veto (post hoc) | Precision-oracle routing (post hoc) |
|---|---|---|---|
| Qwen3-8B | −0.040 [−0.064, −0.021] | −0.004 [−0.008, +0.001] | −0.033 [−0.054, −0.015] |
| Gemini 3.5 Flash-Lite | −0.001 [−0.016, +0.013] | +0.002 [−0.003, +0.009] | −0.010 [−0.018, −0.003] |
| GPT-OSS-120B | −0.029 [−0.049, −0.011] | −0.005 [−0.012, +0.004] | −0.014 [−0.027, −0.003] |

The two post hoc compositions work as follows:
- **Veto:** the specialist may only change Supported → Not Supported. This removes the harm but produces no gain; every interval includes 0.
- **Precision-oracle:** the specialist is used only where the assigned route equals the human target, which removes every false special route while keeping the router's recall.

**Removing every routing false positive still leaves ΔBA negative for all three judges.** A more precise router alone would not have rescued the design. For Gemini it would remove the only source of benefit.

## Interpretation (exploratory)
- **The main failure lies in the specialists, not only in the router.** On correctly identified failures, the specialist prompts made all three judges more likely to accept unsupported sentences.
- **REPLACE_V1 passed this harm through; a veto rule blocks it but adds nothing.**
- **Where FAJC-RAG appeared to help (Gemini), it helped by accident:** specialists acted as a general leniency correction on sentences the router had wrongly flagged.

**Limits:**
- Specialist verdicts exist only for routed sentences. A full oracle, which would also send the 113 unrouted true failures to specialists, and an "all sentences to specialists" baseline both cannot be computed without new model calls.
- These analyses were chosen after the frozen results were known.
