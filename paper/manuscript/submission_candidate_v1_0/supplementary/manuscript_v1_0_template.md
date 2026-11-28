# When Routing Does Not Help: A Pre-Specified Evaluation of NLI-Guided Specialist Routing for LLM Judges of RAG Faithfulness

**[Author names and affiliations to be added]**

*Submission candidate v1.0 (venue-neutral), 2026-11-27. Built from the frozen MEMERAG-EXT outer-test evaluation. Every reported number is generated from `supplementary/numbers_v1_0.json`, which is extracted from the canonical evaluation artifacts listed in `evidence_ledger_v1_0.md`.*

## Abstract

Large language models (LLMs) are widely used as judges of whether sentences in retrieval-augmented generation (RAG) answers are supported by the retrieved evidence. A judge's errors are not uniform: some judges miss unsupported additions more often than contradictions, so sending each sentence to a prompt written for its likely failure type is a plausible way to make the judge more reliable. We evaluate one fully pre-specified version of this idea, FAJC-RAG (Failure-Aware Judge Calibration for RAG).
- **Router:** a frozen multilingual natural-language-inference (NLI) model scores each answer sentence against its retrieved passages, and a fold-specific logistic-regression router uses 15 NLI features to send the sentence to a specialist prompt for unsupported added information (ANI) or for contradiction (CON), or to leave it with the vanilla prompt.
- **Composition:** under the rule REPLACE_V1, a routed sentence takes the same judge's specialist verdict.
- **Evaluation:** we compared FAJC-RAG with each judge's own vanilla verdicts on MEMERAG-EXT (1,352 human-labelled answer sentences from 750 queries in five languages) using five query-grouped outer folds. The judges were Qwen3-8B, Gemini 3.5 Flash-Lite and GPT-OSS-120B. The primary endpoint, the paired change in balanced accuracy (ΔBA), and its inference procedure were fixed before any outer-test metric was computed.

FAJC-RAG **did not improve balanced accuracy for any judge**.
- It significantly lowered balanced accuracy for Qwen3-8B (ΔBA = −0.040, 95% cluster-bootstrap CI [−0.064, −0.021], Holm-adjusted p = 0.0006) and for GPT-OSS-120B (−0.029 [−0.049, −0.011], Holm p = 0.0024).
- For Gemini 3.5 Flash-Lite the change was negligible (−0.001 [−0.016, +0.013], Holm p = 0.9095).
- Descriptively, the intervention also failed on its own targets: the rate at which human-labelled *Adds new information* sentences were judged Supported rose for all three judges, by 4.3 to 13.3 percentage points.

The router recovered 146 of 233 human ANI targets but only 14 of 86 CON targets. Of the 587 sentences it routed to a specialist, 381 had the human target NONE. An independent re-implementation of the analysis reproduced every primary quantity exactly.

Three caveats limit the conclusions.
- The specialist prompts were developed on pooled development partitions that include other folds' test sentences. This asymmetry would favour FAJC-RAG.
- The Qwen3-8B vanilla baseline sent its instruction twice, while the specialist calls sent it once.
- The hosted-model runs used provider-default temperatures.

The contribution is an audited, pre-specified negative result. It shows that a plausible routing design can make an LLM judge worse, and that routing accuracy, specialist behaviour and end-to-end agreement with humans must be evaluated separately.

**Keywords:** retrieval-augmented generation; LLM-as-a-judge; faithfulness evaluation; natural language inference; specialist routing; negative result; meta-evaluation

## 1. Introduction

LLM-as-a-judge evaluation is now a standard way to assess generated text (Zheng et al., 2023; Liu et al., 2023). In RAG, a central judging task is faithfulness: is each answer sentence supported by the passages the system retrieved? Benchmarks with human sentence- or span-level annotations, such as MEMERAG (Cruz Blandón et al., 2025) and RAGTruth (Niu et al., 2024), make it possible to measure how often automatic judges agree with people. Studies of these judges document systematic biases (Zheng et al., 2023; Wang et al., 2024a; Shi et al., 2025). Even strong judges disagree with human support assessments in a substantial share of cases (Thakur et al., 2025b).

A judge can fail in different ways. A RAG answer sentence may **add information** that the evidence does not contain, or it may **contradict** the evidence. In our baseline audit of three judges on MEMERAG-EXT, the judges missed added information much more often than contradictions. For example, Qwen3-8B labelled 39.1% of human *Adds new information* sentences as Supported but only 24.4% of *Contradiction* sentences (§8.1). If a cheap signal could predict which failure a sentence is likely to show, the sentence could be sent to a prompt written for that failure. Natural language inference is a candidate signal: its classes (entailment, neutral, contradiction) correspond loosely to supported, added and contradicted content, and NLI-based checkers are an established family of consistency metrics (Laban et al., 2022; Honovich et al., 2022; Zha et al., 2023).

Whether such routing helps is an empirical question with a plausible negative answer.
- The router adds a second source of error.
- A specialist prompt can shift a judge's decision threshold as well as, or instead of, improving its discrimination.
- A specialist verdict that replaces the vanilla verdict can undo correct decisions as easily as it fixes wrong ones.

We therefore evaluate one fully specified instance of the design, FAJC-RAG. The evaluation has three properties:
1. the primary endpoint, cluster unit, composition rule and statistical procedure were fixed in a frozen contract before any outer-test metric was computed;
2. each judge is compared only with itself, so routing is not confounded with model differences (with one exception, discussed in §11);
3. every primary quantity was reproduced by an independent re-implementation of the analysis.

The result is negative. FAJC-RAG did not improve balanced accuracy for any of three judges and significantly lowered it for two. It also increased the targeted miss rate for added information. We report how the router, the specialists and the composition rule each contributed, and we argue that the negative result is informative for anyone designing failure-aware judging pipelines.

**Contributions.**
1. A pre-specified, audited evaluation of NLI-guided specialist routing for three LLM judges on a multilingual RAG faithfulness benchmark with human labels. Its primary result is negative.
2. A decomposition of the outcome into router targeting, specialist behaviour on routed sentences, and end-to-end agreement with humans. It shows where the design fails.
3. A complete account of the methodological deviations and confounds that bound the conclusions, with an evidence ledger tying every reported number to a hashed artifact.

We do not claim that failure-type routing is a new idea (§2), and we make no claim about model-access tiers: the three judges are single representatives, not samples of tiers.

## 2. Background and Related Work

**RAG faithfulness benchmarks and judges.**
- *Benchmarks.* MEMERAG (Cruz Blandón et al., 2025) provides native-language questions with sentence-level faithfulness annotations for five languages, built on MIRACL (Zhang et al., 2023). Its extended release (MEMERAG-EXT) adds fine-grained categories such as *Adds new information* and *Contradiction*, which we use. RAGTruth (Niu et al., 2024) provides word-level hallucination annotations that distinguish conflicting from baseless content for six generators.
- *Judge-based detection.* RAGAs (Es et al., 2024) and ARES (Saad-Falcon et al., 2024) score faithfulness with prompted or fine-tuned judges; FACTS Grounding (Jacovi et al., 2025) aggregates several judge models. Thakur et al. (2025b) compared GPT-4o support judgments with human assessments in the TREC 2024 RAG Track.
- *Trained detectors.* Lynx (Ravi et al., 2024) is a fine-tuned LLM, while Luna (Belyi et al., 2025) and LettuceDetect (Kovács and Recski, 2025) are trained encoder detectors. FActScore (Min et al., 2023) evaluates long-form factual precision through atomic facts.

These methods use one detector or one prompt per decision. FAJC-RAG instead keeps a single LLM judge and changes only the prompt it receives.

**NLI-based factual-consistency evaluation.** FactCC (Kryscinski et al., 2020), SummaC (Laban et al., 2022), TRUE (Honovich et al., 2022), QAFactEval (Fabbri et al., 2022), AlignScore (Zha et al., 2023) and MiniCheck (Tang et al., 2024) all use entailment-style models as the judge. We use an off-the-shelf multilingual NLI checkpoint (Laurer et al., 2024; He et al., 2023; Williams et al., 2018; Conneau et al., 2018) only as a source of router features; the LLM still delivers the verdict.

**Reliability of LLM judges.**
- *Documented problems.* LLM judges show position, verbosity and self-enhancement biases (Zheng et al., 2023; Wang et al., 2024a; Shi et al., 2025). They favour their own generations (Panickssery et al., 2024), are sensitive to prompt complexity (Thakur et al., 2025a), and can perform near chance on hard objective comparisons (Tan et al., 2025). Gu et al. (2026) survey methods for improving judge reliability.
- *Proposed remedies.*
  - chain-of-thought form filling (Liu et al., 2023);
  - juries of diverse models (Verga et al., 2024);
  - selective escalation to a stronger judge when confidence is low (Jung et al., 2025);
  - training a RAG judge with judge-consistency preference data (ConsJudge; Liu et al., 2025);
  - automatically learning extra evaluation dimensions from a judge's failure cases and adopting them through a confidence gate (APE; Li et al., 2025).

Our study neither aggregates nor escalates across models, and it trains no judge.

**Routing, prompt mixtures and type-specific verification.**
- *Routing between models.* FrugalGPT (Chen et al., 2024) and RouteLLM (Ong et al., 2025) route queries between models to trade cost against quality.
- *Prompt mixtures within one model.* Mixture-of-Prompts (Wang et al., 2024b) routes inputs to region-specific prompts of one model.
- *Typed error detection.* Fine-grained hallucination work trains detectors for typed errors (Mishra et al., 2024; Ji et al., 2024).
- *Closest design.* The closest design we found is RT4CHART (Yu et al., 2026), a preprint. It adapts a second-stage, full-context verification of each claim to the label from the same LLM's own first-pass, chunk-level check, re-searching claims judged baseless from scratch. Other recent preprints route specialist judges to data slices (Zhu et al., 2026), test confidence cascades of fixed-verdict decision models across hallucination types (Liu et al., 2026), and report that a confidence-gated cascade from a cheap verifier to a frontier LLM did no better than random escalation at the same budget (Do Rosario and Atef, 2026).

**Verifier reliability.** Asking a model to check its own output does not reliably help without external feedback (Huang et al., 2024; Stechly et al., 2025; Kamoi et al., 2024). Structured verification can help in generation (Dhuliawala et al., 2024), and a judge's own knowledge can bias its hallucination verdicts (Qi et al., 2025).

**Positioning.** We do not propose a new detector or claim that failure-type routing is new: label-conditioned verification (Yu et al., 2026), same-model prompt mixtures (Wang et al., 2024b) and confidence-based escalation (Jung et al., 2025) precede this work.
- *Searches.* We ran literature searches on 2026-11-21 and a Semantic Scholar forward-citation search of RAGTruth, MEMERAG and RT4CHART (see Supplementary S6).
- *What they found.* We found no study that uses an external NLI signal and a learned router to send RAG answer sentences to failure-type-specific prompts of the same LLM judge and evaluates the result against that judge's vanilla verdicts under a pre-specified protocol.
- *Limits.* The searches screened abstracts and covered one index, so this statement is bounded by them.

Our contribution is an evaluation, not a method claim.

## 3. Research Questions and Scope

The study began from a broader proposal. Its research questions covered five topics:
- judge reliability across access configurations;
- concentration of errors in failure categories;
- failure-aware correction;
- comparison with an APE adaptation;
- external validation on the SAID benchmark.

Only part of that plan was carried out (Table 10; `methodological_deviations_v1_0.md`). The completed evidence supports three research questions:

- **RQ1 (confirmatory).** On held-out MEMERAG-EXT sentences, does FAJC-RAG under REPLACE_V1 change balanced accuracy relative to the same judge's vanilla verdicts, for each of three judges?
- **RQ2 (descriptive).** Does FAJC-RAG reduce the targeted miss rates (P(predict Supported) on human *Adds new information* and *Contradiction* sentences) without increasing false rejection of human-supported sentences?
- **RQ3 (descriptive).** How well does the NLI router identify the human failure categories, and how do routing errors and specialist behaviour combine to produce the end-to-end result?

**Out of scope or not completed:**
- **APE adaptation.** No pointwise adaptation of APE was implemented, so no comparison with it exists.
- **SAID.** No validation on SAID was run.
- **RAGTruth.** A transfer of the frozen pipeline to RAGTruth QA was specified and partly executed, but stopped before completion. No RAGTruth result is reported (§11).

## 4. Dataset and Human-Label Characteristics

MEMERAG-EXT contains 750 queries (150 per language) and 1,352 unique answer sentences in English, German, Spanish, French and Hindi (Table 1). Each sentence comes with five retrieved passages (MIRACL Wikipedia text). Each has a binary human majority label, `gold_factuality`: 986 sentences are Supported and 366 Not Supported. Each also has a fine-grained category, `gold_fine_grained_factuality`.
- *Primary failure strata:* *Adds new information* (233) and *Contradiction* (86).
- *Supported controls:* *Direct paraphrase* (456) and *Logical conclusion* (404).
- *Other:* the category *Other* (126 sentences, all labelled Supported) and five rare failure categories with 47 sentences in total (5–13 each).

Every sentence in the failure categories is labelled Not Supported. Kappa is therefore undefined within a failure stratum, which is why we report miss rates there.

**Table 1.** MEMERAG-EXT majority-vote population. Sentence counts per language match the evaluation artifacts; class splits come from the frozen dataset audit.

| Language | Queries | Sentences | Supported | Not Supported |
|---|---:|---:|---:|---:|
| English | 150 | 226 | 174 | 52 |
| German | 150 | 272 | 201 | 71 |
| Spanish | 150 | 276 | 224 | 52 |
| French | 150 | 370 | 232 | 138 |
| Hindi | 150 | 208 | 155 | 53 |
| **Total** | **750** | **1,352** | **986** | **366** |

**Router targets.** The router's three-class target was derived from the fine-grained category:
- ANI = *Adds new information* (233);
- CON = *Contradiction* (86);
- NONE = all other categories (1,033). This includes the 47 Not Supported sentences in the rare failure categories, so 1,033 = 986 Supported + 47 Not Supported.

**Folds.** The five outer folds are grouped by query and were assigned without gold labels: 150 queries per fold, with 274, 277, 271, 261 and 269 sentences. Within each fold's outer-training pool (600 queries), disjoint development (450 queries) and calibration (150 queries) partitions were used to fit the router and to select its threshold.

**Context isolation.** MEMERAG-EXT exposes passage text but no source-document identifiers. The folds therefore guarantee query-level and exact-context-text isolation (736 exact-context groups), not isolation at the level of latent source documents.

## 5. Methodology

### 5.1 Vanilla judge

Each judge receives the instruction `baseline-factuality-v1`, the question, the five passages and the candidate sentence. It returns a JSON object with a binary verdict (*Supported* / *Not Supported*) and a short rationale. The instruction restricts evidence to the supplied context and labels a sentence Not Supported if any of its factual content is unsupported. Every sentence was judged once.

### 5.2 NLI features

For each sentence and each passage, the frozen model `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` (revision `8adb042d`) is run on CPU in FP32.
- **Windows.** The premise is a passage window of at most 320 tokenizer tokens with a 64-token overlap. The hypothesis is the complete sentence, never truncated. Every premise–hypothesis pair fits within 512 positions.
- **Passage scores.** For each passage *p* and class *c* ∈ {entailment, neutral, contradiction}, the passage score $m_{p,c}$ is the maximum window probability.
- **Features.** Across the *K* = 5 passage scores, five statistics are computed per class: maximum, mean, mean of the top two, minimum and population standard deviation. This gives 15 features.

### 5.3 Router

For outer fold *k*, a three-class logistic regression (C = 1, lbfgs, balanced class weights, seed 42) is fitted on fold *k*'s development partition. A threshold $t_k$ is then chosen on fold *k*'s calibration partition by a fixed lexicographic objective:
1. maximise three-class balanced accuracy;
2. then maximise macro-F1;
3. then minimise the special-route rate;
4. then take the larger threshold.

The grid runs from 0.34 to 0.95 in steps of 0.01. The selected thresholds were $t$ = 0.52, 0.34, 0.40, 0.38 and 0.36 for folds 0–4. With router probabilities $P_k(\cdot \mid s)$, the route of sentence *s* is

$$\text{route}(s) = \begin{cases} \arg\max_{r \in \{\text{ANI},\text{CON}\}} P_k(r \mid s) & \text{if } \max\big(P_k(\text{ANI}\mid s),\, P_k(\text{CON}\mid s)\big) \ge t_k,\\ \text{NONE} & \text{otherwise,}\end{cases} \tag{1}$$

with an exact tie going to ANI.

**Router history.** This NLI router replaced two earlier candidate representations. Both failed their development-only checks, before any outer-test call (Table 10):
- a multilingual sentence-embedding router (mean development ANI-vs-NONE ROC-AUC 0.493);
- a TF-IDF router, which predicted NONE almost exclusively.

**NLI router's development performance.** Mean out-of-fold three-class balanced accuracy was 0.498 (SD 0.043), and mean ANI-vs-NONE ROC-AUC was 0.716 (SD 0.015). This is modest discrimination.

### 5.4 Specialist verifiers

Each specialist instruction is run with the same model as the judge's vanilla call. It returns the same two fields: verdict and rationale.
- **ANI** (`fajc-ani-v2-development`) tells the judge to examine only the claims the sentence makes: an omission is not grounds for Not Supported, but an unsupported claim or a contradiction is.
- **CON** (`fajc-con-v0-development`) tells the judge to search explicitly for direct conflicts, reversals or negations, and not to treat a claim as contradictory merely because the context does not mention it.

A specialist request contains the question, passages and sentence, never the vanilla verdict.

### 5.5 Composition (REPLACE_V1)

For sentence *s* and judge *j*, let $v_j(s)$ be the vanilla verdict and $a_j(s)$, $c_j(s)$ the ANI- and CON-specialist verdicts. The FAJC-RAG verdict is

$$f_j(s) = \begin{cases} a_j(s) & \text{route}(s) = \text{ANI}\\ c_j(s) & \text{route}(s) = \text{CON}\\ v_j(s) & \text{route}(s) = \text{NONE.}\end{cases} \tag{2}$$

Missing verdicts are never back-filled. Under REPLACE_V1 a specialist can change a vanilla verdict in either direction. Figure 1 summarises the pipeline.

![Figure 1. FAJC-RAG pipeline. Each answer sentence receives a vanilla judge call and 15 NLI features from a frozen multilingual NLI model. A fold-specific logistic-regression router assigns ANI, CON or NONE (Eq. 1). Routed sentences receive one specialist call from the same judge, whose verdict replaces the vanilla verdict (REPLACE_V1, Eq. 2); NONE keeps the vanilla verdict.](figures/figure1_fajc_rag_pipeline.png)

The original repository did not specify how to combine verdicts. The investigator chose REPLACE_V1, recorded in the evaluation contract, before any outer-test metric was computed. A one-directional "veto" rule, under which a specialist may only change Supported to Not Supported, is a legitimate alternative. It was not evaluated; any later analysis of it would be post hoc.

## 6. Experimental Setup

**Judges.** Table 2 lists the three judge configurations and the execution differences that matter for comparability.

**Table 2.** Judge configurations and within-judge comparability of the vanilla and specialist arms.

| Judge | Model / runtime | Sampling | Vanilla arm | Specialist arm | Comparability note |
|---|---|---|---|---|---|
| Qwen3-8B | `qwen3:8b` (Q4_K_M, ID `500a1f067a9f`) via Ollama | temperature 0, seed 42, `think=false`, context 4,096 | Ollama 0.34.2 on a Kaggle T4 GPU. Instruction sent **twice** (system message and start of user message) | Run locally, Ollama version not recorded. Instruction sent once. | Prompt packaging differs between arms (§11). Response-schema objects differ but enforce the same two fields. Latencies not comparable across hosts. |
| Gemini 3.5 Flash-Lite | `gemini-3.5-flash-lite` (Google) | no temperature sent; provider default unknown | Google SDK | Raw REST | Transport differs between arms. Hosted model cannot be pinned; returned identifier is an alias. |
| GPT-OSS-120B | `openai/gpt-oss-120b` via Groq | no temperature sent; provider default | Groq API | Groq API | Response-schema objects differ but enforce the same two fields. Hosted model cannot be pinned. |

**Calls.** Every judge produced exactly one successful vanilla verdict for each of the 1,352 sentences and one specialist verdict for each of the 587 routed sentences: 411 ANI and 176 CON, identical across judges because routing does not depend on the judge. Historical failed requests are kept as execution records and are not part of the prediction denominator.

**Integrity checks.** The evaluator's integrity report passed 141 of 141 checks. Its three warnings noted that standalone audit files were missing for Qwen baseline folds 2–4. An independent audit of all 1,352 Qwen vanilla records then passed 54 of 54 checks in every fold.

## 7. Statistical Analysis

The analysis was frozen in an evaluation contract before scoring. For a binary verdict with Supported (S) and Not Supported (NS) classes, balanced accuracy is the mean of the two class recalls, and the primary endpoint is the paired difference:

$$\mathrm{BA} = \tfrac{1}{2}\left(\mathrm{recall}_{S} + \mathrm{recall}_{NS}\right), \qquad \Delta\mathrm{BA}_j = \mathrm{BA}\big(f_j\big) - \mathrm{BA}\big(v_j\big). \tag{3}$$

Both systems are scored on the same 1,352 sentences, pooled out of fold.

- **Primary test.** One two-sided test of ΔBA per judge, with Holm's step-down adjustment across the three judges (family-wise α = 0.05; Holm, 1979).
- **Secondary endpoints.** Δκ (Cohen's kappa), Δaccuracy and Δmacro-F1. Each forms its own Holm family of three tests.
- **Cluster unit.** The query (750 clusters).
- **Confidence intervals.** 95% paired percentile cluster bootstrap (Efron, 1979; Field and Welsh, 2007), stratified by outer fold because each fold has its own router. In each of B = 10,000 replicates (seed 42), each fold's 150 queries are resampled with replacement, and both systems' predictions travel together.
- **p-values.** Two-sided paired cluster permutation test with 10,000 permutations (seed 43). In each permutation, the vanilla and FAJC-RAG predictions of all sentences in a query are swapped together with probability ½. The p-value is $p = (1 + \#\{b : |\Delta^{*}_{b}| \ge |\Delta_{\mathrm{obs}}|\}) / (1 + B)$.
- **Sensitivity analysis.** Clustering by exact-context group (736 groups).
- **Accuracy tests.** A clustered McNemar test (Durkalski et al., 2003) as a secondary check for Δaccuracy.
- **Descriptive only.** Results by fold, language, route and fine-grained category. For a category *c*, the miss rate is $\Pr(\text{predict } S \mid c)$, and its paired change carries a cluster-bootstrap CI but no test.

**Independent re-validation.** The full analysis was re-implemented from the frozen contract, without access to the original code paths, and compared item by item. Of 743 explicitly keyed items:
- 717 matched exactly;
- 8 differed by expected Monte Carlo variation, all in the context-group sensitivity analysis and inside the frozen tolerance;
- 18 were not comparable;
- 0 were unexpected.

Across 20 further pre-declared seed pairs, and at B = 100,000, no Holm decision changed.

## 8. Results

### 8.1 Baseline reliability

Without routing, the three judges reached balanced accuracies of 0.749 (Qwen3-8B), 0.806 (Gemini 3.5 Flash-Lite) and 0.836 (GPT-OSS-120B), with κ = 0.507, 0.513 and 0.625 respectively (Tables 3 and 4). They had different operating points:
- Qwen3-8B was lenient: Supported recall 0.878, Not Supported recall 0.620.
- Gemini 3.5 Flash-Lite was strict: Supported recall 0.729, Not Supported recall 0.883.
- GPT-OSS-120B was balanced: 0.847 and 0.825.

Errors concentrated on added information. Vanilla miss rates on *Adds new information* were 0.391, 0.129 and 0.193, against 0.244, 0.035 and 0.070 on *Contradiction* (Table 6).

### 8.2 Primary endpoint (RQ1)

{{TABLE:table3_primary_endpoint.md|**Table 3.** Primary endpoint. Balanced accuracy pooled out of fold (n = 1,352 sentences per judge). 95% CIs are paired query-cluster bootstrap intervals stratified by fold (B = 10,000); p-values are paired query-cluster permutation tests (10,000 permutations); Holm adjustment is across the three judges.}}

![Figure 2. Paired change in balanced accuracy, ΔBA = BA(FAJC-RAG) − BA(vanilla), with 95% paired query-cluster bootstrap confidence intervals (n = 1,352 sentences and 750 query clusters per judge). The dashed line marks no change.](figures/figure2_delta_balanced_accuracy.png)

FAJC-RAG did not improve balanced accuracy for any judge (Table 3, Figure 2).
- **Qwen3-8B:** balanced accuracy fell by 4.0 percentage points, a statistically supported decrease (Holm p = 0.0006).
- **GPT-OSS-120B:** it fell by 2.9 points (Holm p = 0.0024).
- **Gemini 3.5 Flash-Lite:** the change was −0.1 points, with an interval centred on zero.

The context-group sensitivity analysis gave the same conclusions (Supplementary Table S2). The descriptive mean ΔBA across judges was −0.023 (joint cluster-bootstrap 95% CI [−0.036, −0.012]). This is not a pooled test.

### 8.3 Secondary endpoints and class-wise behaviour

{{TABLE:table4_secondary_endpoints.md|**Table 4.** Secondary endpoints. Each metric forms its own Holm family across the three judges. Intervals and tests as in Table 3. Secondary results are supporting evidence only.}}

For Qwen3-8B and GPT-OSS-120B, κ, accuracy and macro-F1 all decreased, with every Holm-adjusted p ≤ 0.0234. For Gemini 3.5 Flash-Lite, accuracy rose by 0.016 (Holm p = 0.0234), while the changes in κ and macro-F1 were not significant.

Gemini's accuracy gain together with a null BA change reflects a shift in operating point, not better discrimination (Table 5):
- Supported recall rose from 0.729 to 0.766;
- Not Supported recall fell from 0.883 to 0.844.

Supported is the majority class (72.9% of sentences), so accuracy weights the first change more heavily than BA does.

{{TABLE:table5_recalls_and_transitions.md|**Table 5.** Class recalls and verdict transitions (descriptive). NS = Not Supported; S = Supported. "Became correct/incorrect" counts sentences whose FAJC-RAG verdict is correct where the vanilla verdict was wrong, or vice versa; all other sentences kept their correctness.}}

The changes have a consistent direction.
- **Not Supported recall** fell for every judge.
- **Most changed verdicts** went from Not Supported to Supported: 46 of 57 for Qwen3-8B, 60 of 70 for Gemini and 48 of 79 for GPT-OSS-120B.
- **Net effect:**
  - Qwen3-8B: routing made 42 verdicts incorrect and 15 correct;
  - GPT-OSS-120B: 51 incorrect and 28 correct;
  - Gemini 3.5 Flash-Lite: 24 incorrect and 46 correct.

### 8.4 Targeted failure categories (RQ2)

{{TABLE:table6_category_conditioned_rates.md|**Table 6.** Probability of predicting Supported, conditional on the human fine-grained category (descriptive; no tests). For the failure categories this is the miss rate (lower is better); for the supported controls it is one minus the false-rejection rate (higher is better). 95% CIs for the paired change are query-cluster bootstrap intervals.}}

![Figure 3. Probability of predicting Supported, by human category, for vanilla and FAJC-RAG verdicts. Left two panels: miss rates on the two targeted failure categories (lower is better). Right two panels: supported controls (higher is better). Vertical axes differ between panels.](figures/figure3_category_conditioned_prediction_rates.png)

FAJC-RAG was meant to lower the miss rate on its two targeted categories. It did not (Table 6, Figure 3).
- **Adds new information:** the miss rate *rose* for all three judges:
  - Qwen3-8B: 0.391 → 0.524, Δ = +0.133 [+0.080, +0.187];
  - Gemini 3.5 Flash-Lite: 0.129 → 0.180, +0.052 [+0.020, +0.085];
  - GPT-OSS-120B: 0.193 → 0.236, +0.043 [+0.005, +0.085].
- **Contradiction:** the miss rate was essentially unchanged for Qwen3-8B (−0.012) and Gemini 3.5 Flash-Lite (+0.012), and rose for GPT-OSS-120B (+0.047 [+0.008, +0.150]).
- **Supported controls:** false rejection fell for Gemini 3.5 Flash-Lite on both controls, and changed little for the other two judges.

These results are descriptive. They show the intervention trading recall of unsupported content for leniency, the opposite of its purpose.

## 9. Routing Analysis (RQ3)

{{TABLE:table7_routing_confusion_matrix.md|**Table 7.** Router confusion matrix on the 1,352 outer-test sentences. Rows are the human router target, derived from the fine-grained category; columns are the assigned route. Router recall divides by the row total; route precision divides by the column total. Routing does not depend on the judge, so the matrix is identical for all three judges.}}

![Figure 4. Router confusion matrix (counts, with row proportions in parentheses; denominators are the human-target row totals shown on the vertical axis). Rows: human router target. Columns: assigned route.](figures/figure4_routing_confusion_matrix.png)

The router separated the categories only weakly (Table 7, Figure 4).
- **ANI targets:** it sent 146 of the 233 to the ANI route (recall 0.627), 30 to CON and 57 to NONE.
- **CON targets:** it sent only 14 of the 86 to the CON route (recall 0.163); 56 went to NONE and 16 to ANI.
- **Human-NONE sentences:** 381 of 1,033 were sent to a specialist (249 ANI, 132 CON).
- **Precision:** of the 587 specially routed sentences, 381 (64.9%) had target NONE. Route precision was 0.355 for ANI and 0.080 for CON.
- **Unrouted failures:** in the other direction, 113 of the 319 ANI or CON targets received no specialist call.

Routing errors determine which sentences specialists ever see. Specialists judged only the 587 routed sentences, so they could not correct a missed failure on the 113 unrouted targets. Conversely, they re-judged 381 sentences whose human target was NONE, many of which the vanilla judge had already classified correctly.

{{TABLE:table8_route_conditioned_recalls.md|**Table 8.** Recalls within each special route, vanilla versus specialist verdicts (descriptive). Routed subsets are selected by the router, not drawn at random, so these figures describe specialist behaviour on these subsets and are not population estimates. "Net corrected" = became correct − became incorrect.}}

On the routed subsets, the specialist verdicts had lower Not Supported recall than the vanilla verdicts for every judge on both routes (Table 8). For example, on the CON route, Not Supported recall fell from 0.691 to 0.545 for Qwen3-8B and from 0.818 to 0.709 for Gemini 3.5 Flash-Lite.
- **Five of six judge–route cells:** Supported recall rose.
- **GPT-OSS-120B on the CON route (the exception):** Supported recall also fell, from 0.760 to 0.711.

**Decomposition.** The end-to-end effect therefore combines three steps:
1. weak routing, which sends many already-correct sentences to a specialist and misses most contradictions;
2. specialists that, on the routed sentences, are more willing to accept a sentence as Supported than the vanilla prompt;
3. a composition rule that lets the specialist overturn the vanilla verdict in either direction.

Whether this combination helps a judge depends on its starting operating point.
- **Gemini 3.5 Flash-Lite**, the strictest judge at baseline, had many false rejections to recover. Its net verdict change was positive (+22), but its BA was unchanged.
- **Qwen3-8B** (−27) and **GPT-OSS-120B** (−23) lost more correct Not Supported verdicts than they gained.

## 10. Discussion

**Why the negative result is informative.** Failure-aware routing is intuitive: send likely additions to an "added information" check and likely contradictions to a "contradiction" check. Our results show that the design has to clear three separate bars:
1. the router must find the failures;
2. the specialists must judge the routed sentences better than the vanilla prompt does;
3. the composition rule must convert better specialist judgments into better final verdicts.

On MEMERAG-EXT, none of the three held. These bars are distinct quantities, and a pipeline can be "sophisticated" at each stage while its end-to-end agreement with humans gets worse. Reporting only the final metric would hide where the design fails. Reporting only router metrics or specialist-subset accuracy would overstate its value.

**Routing is not identification.** Assigning a sentence to the ANI route is not evidence that it contains added information. In this study, most special routes had the human target NONE. The specialist prompt then acted mostly on sentences that were not the failure it was written for. The weak contradiction recall (14 of 86) is especially limiting: contradictions were the category vanilla judges already handled best, and the router rarely found them.

**Specialists shifted the operating point.** Both specialist instructions explicitly warn against over-rejection: omissions do not make a sentence unsupported, and absence from the context is not a contradiction. On the routed sentences, these instructions made every judge more willing to accept a sentence as Supported. That is helpful only for a judge that starts too strict, as Gemini 3.5 Flash-Lite did. It is harmful for a lenient judge such as Qwen3-8B, whose largest problem was already missing added information. A specialist prompt thus behaves partly like a threshold adjustment, and its value depends on the judge it is paired with.

**What the result does not show.** It does not show that NLI signals are useless for judging, that every routing design fails, or that specialists cannot help with better targeting. The study evaluates one pre-specified configuration. The router's development discrimination was modest (ANI-vs-NONE ROC-AUC 0.716). The veto composition rule was not tested. The router's strict use of the human fine-grained category as its target, with *Other* and the rare failure categories mapped to NONE, also limits what any router could achieve.

**Cost.** As executed, FAJC-RAG made 1,939 LLM calls per judge instead of 1,352, a 43.4% increase (Table 9). Under REPLACE_V1, a deployed system would not need a vanilla call for routed sentences, so it would make 1,352 calls plus NLI routing on every sentence. NLI feature extraction for the 1,352 sentences took 5,411 s on CPU. No paid-tier cost estimate is made: the local runs and the free provider tiers recorded zero cost.

{{TABLE:table9_calls_latency_tokens.md|**Table 9.** Calls, latency and tokens as executed. Qwen3-8B vanilla and specialist calls ran on different hosts (Kaggle T4 GPU and a local CPU machine), so their latencies are not comparable. Specialist token counts were not recorded for Qwen3-8B.}}

## 11. Threats to Validity and Limitations

We separate demonstrated problems from possible ones. The full register is in `methodological_deviations_v1_0.md`; Table 10 summarises it.

1. **Specialist prompt development was not nested within outer folds (methodological asymmetry; possible leakage).**
   - *What happened.* The specialist prompts carry `-development` tags. They were developed on runs over the pooled development partitions of all five outer folds: 3,566 development rows, recorded in the verifier development manifests. Each sentence is an outer-test sentence in exactly one fold, so development material for one fold's prompts included sentences that are test sentences in other folds.
   - *What is not known.* We have not established whether, or how much, this information shaped the final prompt wording.
   - *Direction of bias.* Any resulting bias would favour FAJC-RAG. The observed decreases are therefore not explained by this asymmetry, but any FAJC-RAG advantage would have been suspect.
   - *Contrast with the router.* The router and its thresholds, by contrast, were fitted strictly within each fold's development and calibration partitions.
2. **Qwen3-8B prompt-packaging confound (unresolved).**
   - *What happened.* The historical Qwen3-8B vanilla requests sent the instruction twice, as the system message and again at the start of the user message. The specialist requests sent it once. An independent audit confirmed this from request-body hashes for 1,352 of 1,352 vanilla records and 587 of 587 specialist records.
   - *Consequence.* For Qwen3-8B, the vanilla-versus-FAJC-RAG contrast also changes prompt packaging. A matched-prompt diagnostic was drafted but never run, so the size and direction of this confound are unknown. The Qwen3-8B ΔBA should not be attributed to routing alone.
3. **Other within-judge differences.**
   - The vanilla and specialist response-schema objects differ for Qwen3-8B and GPT-OSS-120B (generated versus hand-written), although both enforce the same two fields and verdict values.
   - Gemini vanilla calls used the SDK, while specialist calls used raw REST.
   - Gemini and GPT-OSS calls sent no temperature, so both ran at provider defaults (unknown for Gemini). Stored specialist metadata showing `"temperature": 0` is inaccurate.
   - Hosted models cannot be pinned, and Gemini returns an alias, so backend changes between the vanilla and specialist runs cannot be ruled out.
4. **Gold-label access deviation (documented; no performance information derived).** During the independent review's structural preflight, the gold-label columns were read before the user had approved label analysis.
   - *Scope of the access.* The class counts (986 / 366) were computed and checked against the frozen contract. The labels were joined with predictions in memory, and only a hash of that table was saved.
   - *No metric was computed.* No prediction was compared with a label.
   - *Status.* The deviation is recorded and was accepted as a disclosed deviation. It did not affect any reported result.
5. **NLI checkpoint provenance (unresolved).**
   - *Fine-tuning data.* A surface-overlap scan found no substantive overlap between the checkpoint's documented fine-tuning corpora (MultiNLI train, XNLI dev) and MEMERAG-EXT.
   - *Pretraining data.* Overlap with the CC100 pretraining corpus was not assessed. Because MEMERAG-EXT passages are Wikipedia text, such overlap is plausible.
   - *Weights.* The byte identity of the weights used in the historical extraction is unresolved, because no weight hash was recorded at load time. A later regeneration with the pinned revision reproduced all 7,519 historical window probabilities exactly (maximum absolute difference 0.0) and all 1,352 routing decisions, which is consistent with, but does not prove, identical weights.
   - *Conclusion.* We do not claim the checkpoint is free of contamination.
6. **Composition rule and pre-specification evidence.**
   - REPLACE_V1 was an investigator choice made before scoring. It was not part of the original method description.
   - The contract's `frozen_utc` field is a placeholder. The pre-scoring chronology rests on filesystem timestamps and session order, not cryptographic timestamping, and the first scoring run's manifest was overwritten.
   - The study is pre-specified under a frozen protocol, not publicly preregistered.
7. **Sample size and scope.**
   - *Clusters.* The analysis rests on 750 query clusters of unequal size. The Kish size-based effective number of clusters (Kish, 1965) is 314.3.
   - *Strata.* Fold, language and category strata are small, and the rare failure categories (5–13 sentences) are not analysed.
   - *Generalisation.* Three judges and one benchmark do not support claims about judges in general or about access tiers.
8. **Planned work not completed.**
   - *APE and SAID.* The proposal's APE comparison and SAID validation were not run.
   - *RAGTruth status.* The frozen pipeline was specified for a two-judge zero-shot transfer to RAGTruth QA, and its pre-inference gates passed:
     - NLI parity;
     - the TEST sentence table;
     - NLI extraction for 5,641 sentences;
     - routing;
     - the frozen schedule.
   - *Why it stopped.* Judge inference stopped after 802 of 8,459 scheduled Qwen3-8B calls and 304 of 8,459 GPT-OSS-120B calls, without a completion record.
   - *What is reported.* No RAGTruth prediction is used or reported here, and no RAGTruth test label was read.

{{TABLE:table10_deviation_summary.md|**Table 10.** Planned versus completed work, and principal deviations (summary; the full register is in `methodological_deviations_v1_0.md`).}}

## 12. Reproducibility and Data Availability

All analysis inputs and outputs are identified by SHA-256 hash in the evidence ledger (`evidence_ledger_v1_0.md`). The components available for reproduction are:
- the frozen evaluation contract;
- the evaluator;
- the canonical prediction table;
- the statistical outputs;
- the independent re-implementation and its item-by-item comparison.

**Determinism.** The NLI features and routing decisions are reproducible from the pinned model revision: the regeneration described in §11 matched exactly.

**Rebuilding the paper's numbers.** Every table and figure in this paper is generated by scripts in `supplementary/scripts/` from `supplementary/numbers_v1_0.json`, which is itself extracted read-only from the canonical artifacts. No paper number is typed by hand.

**Data and licences.** MEMERAG-EXT is a public release (Cruz Blandón et al., 2025). Derived predictions and statistics can be shared subject to the dataset licence. Judge request and response logs exist for all calls, and the hosted-provider logs record model identifiers and usage where providers returned them.

## 13. Conclusion

We evaluated a pre-specified NLI-guided specialist-routing pipeline for three LLM judges of RAG faithfulness on MEMERAG-EXT.
- **Primary result.** It did not improve balanced accuracy for any judge. It significantly lowered BA for Qwen3-8B and GPT-OSS-120B, and left Gemini 3.5 Flash-Lite unchanged.
- **Targeted failures.** It raised the miss rate on added information, the failure it targeted most directly.
- **Why.** The router identified added information only moderately well and contradictions poorly. The specialist prompts made judges more willing to accept routed sentences as Supported, and the replace-style composition passed those shifts through to final verdicts.

Failure-aware judging pipelines should be evaluated stage by stage, against human labels, and per judge, because the same intervention can help one judge's operating point and harm another's. The conclusions are bounded by:
- the non-nested development of the specialist prompts;
- the unresolved Qwen3-8B prompt-packaging confound;
- provider-default sampling for the hosted judges;
- a single benchmark.

## References

{{REFERENCES}}

## Supplementary Material

Provided in `supplementary/`:
- **S1.** Per-fold and per-language ΔBA (Table S1).
- **S2.** Context-group sensitivity analysis and clustered McNemar tests (Table S2).
- **S3.** Validation and reproducibility checks (`supplementary/validation_summary_v1_0.md`).
- **S4.** Extracted numbers with input hashes (`supplementary/numbers_v1_0.json`).
- **S5.** Scripts that generate every table and figure (`supplementary/scripts/`).
- **S6.** Literature search, forward-citation search and reference verification records (copied from `paper/manuscript/`).
