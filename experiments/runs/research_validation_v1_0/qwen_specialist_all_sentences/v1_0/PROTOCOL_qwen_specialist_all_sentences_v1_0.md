# Qwen3-8B specialists on all sentences: protocol v1.0 (post hoc diagnostic)

- **Status:** written 2026-11-28, before any call and before any label is joined. It becomes effective on the user's approval.
- **Authorisation:** the user replied "Lets do that kaggle run as well" on 2026-11-28, about the proposed "specialist on all sentences" run.
- **Role:** POST HOC / EXPLORATORY. It is designed after the frozen results and the post hoc decomposition were known. No frozen result, route, threshold or prompt changes. There are no hypothesis tests and no Holm family.

## 1. Purpose
The post hoc decomposition could not separate router failure from specialist failure, because specialist verdicts exist only for the 587 routed sentences. This run obtains Qwen3-8B ANI- and CON-specialist verdicts for **all 1,352** outer-test sentences. That makes three things computable:
- the specialists' effect without any router;
- a full oracle router that uses the human category;
- the frozen FAJC-RAG design re-run on a single host, removing the host difference between the vanilla and specialist arms.

## 2. Requests (built locally; no labels uploaded)
- **Coverage:** two requests per sentence, ANI specialist and CON specialist: 2,704 in total.
- **Construction:** byte-identical to the frozen outer-test verifier runner (`fajc_heldout_verifier_runner_v1_2.py`, which calls `scripts/33_run_fajc_verifier_development.py`):
  - system message = the frozen instruction (`fajc-ani-v2-development`, SHA-256 `b6362585…`; `fajc-con-v0-development`, SHA-256 `03136fe8…`);
  - user message = `format_user_input(question, contexts, sentence)`;
  - the strict verdict/rationale schema, `think=false`, `temperature 0`, `seed 42`, compact JSON serialisation.
- **Replication check (passed at build time):** for the 587 originally routed sentences, the rebuilt body for the routed specialist reproduced the recorded `request_body_sha256` in **587/587** cases.
- **Upload file:** `kaggle_upload/qwen_spec_requests_v1_0.jsonl`, 2,704 rows, SHA-256 `4153f9d16f2caefef7ef9f0339941b7a7c1e856903f746aa64d9dd7c16b28958`.
- **Order:** seeded sentence permutation (seed 20261129) and a seeded ANI/CON order within each sentence.

## 3. Execution
The same request settings as the packaging diagnostic. The only change is speed: two Ollama servers, one per T4 GPU (`CUDA_VISIBLE_DEVICES` 0/1), pull from a single queue in the frozen order. Each result records which GPU served it. The generator is `../kaggle_dual_gpu_notebook_v1_0.py`; an offline smoke test against mock servers passed. Settings:
- Kaggle T4, Ollama 0.34.2;
- the `qwen3:8b` digest must start with `500a1f067a9f`, or the run stops with no substitution;
- 3 attempts per call, 2 s backoff, 180 s timeout;
- append-only logging of every result, plus a run manifest with the results hash.

## 4. Analysis (labels only after every integrity check passes)
**Integrity checks:**
- request-file hash;
- exactly one valid verdict for each of the 2,704 (sentence, specialist) pairs;
- identity and hash match with the upload;
- Ollama version 0.34.2;
- model digest;
- manifest results hash.

**Reference vanilla:** Variant B (single instruction) from the packaging diagnostic's Kaggle run. It uses the same Ollama version and host type, in a different session.

**No labels:**
- **R1. Host replication.** Agreement of the re-run specialist with the original specialist verdict on the 587 routed sentences.

**Labels.** ΔBA versus vanilla B, each with a 95% paired query-cluster bootstrap CI stratified by fold (B = 10,000, seed 42):
- **D1. ANI-all:** the ANI specialist verdict on every sentence.
- **D2. CON-all:** the CON specialist verdict on every sentence.
- **D3. FAJC-RAG, single host:** frozen routes; routed sentences take the re-run specialist verdict, NONE sentences take B.
- **D4. Full oracle routing:** human ANI → ANI specialist; human CON → CON specialist; all others → B.

**Descriptive:** P(predict Supported) by human category (*Adds new information*, *Contradiction*, *Direct paraphrase*, *Logical conclusion*) for B, ANI-all and CON-all, with paired bootstrap CIs.

## 5. Interpretation rule (fixed now)
- If the D4 interval lies below or includes 0, then even perfect routing does not help, and the specialists are the bottleneck.
- If D4 is clearly positive while D3 is not, the router is the bottleneck.
- D1 and D2 describe whether each specialist acts as a better or worse general-purpose judge than vanilla.

## 6. Disclosed limitations
- Vanilla B and the specialists come from different Kaggle sessions. Ollama GPU outputs are not bit-identical across sessions; the packaging diagnostic's re-run agreement was 97.6%.
- Only Qwen3-8B is covered. Hosted judges are not re-run.
- The run is post hoc. It is reported as exploratory, separately from the frozen primary result.

## 7. Execution record (added after the run; analysis unchanged)

**Kaggle run.** The run used GPU T4 x2 (two Tesla T4s), Ollama 0.34.2 on both servers and model digest `500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41`.
- Start: 2026-11-28 06:58:03Z. Finish: 08:29:22Z.
- Calls: 2,704 of 2,704 succeeded. There were 0 failure records and 0 retries, and the time budget was not hit.
- Results SHA-256: `b6f7e3b8…46ba0`.

**Analysis.** `analyse_results_v1_0.py` was run unchanged and every integrity check passed, including the check that the vanilla-B results are unchanged. Output: `analysis_v1_0.json`.

**Verification note on D4.** D4 ΔBA is exactly 0. This was checked by hand from the category counts:
- On the 233 *Adds new information* sentences, the ANI specialist produced 3 more misses than B (116 vs 113 judged Supported).
- On the 86 *Contradiction* sentences, the CON specialist produced 3 fewer misses (21 vs 24).

The net change in Not-Supported recall is zero, so the exact tie is genuine and not a bug.
