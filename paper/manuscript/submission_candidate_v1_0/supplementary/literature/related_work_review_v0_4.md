# Related-work review and bibliographic verification (v0.4)

*Prepared 2026-11-21 for `manuscript_draft_v0_3.md` / `references_v0_1.bib`. No existing file was edited. Verification used only primary landing pages (ACL Anthology, arXiv abs pages, PMLR / ICLR / NeurIPS proceedings, Crossref REST API, doi.org handle API, publisher catalogue pages). Descriptions in Section B are restricted to what the abstract or landing page states. Anything I could not confirm on a primary page is flagged.*

---

## Section A. Verification of existing references (25 printed + 1 bib-only)

Status: **OK** = all fields in the manuscript reference list match the primary source; **CORRECTED** = a field should change (correction given); **UNVERIFIED** = could not be confirmed.

| # | Reference (manuscript key) | Status | Correction / note | Verification URL |
|---|---|---|---|---|
| 1 | Chen, Zaharia, Zou (2023) FrugalGPT | **CORRECTED** | arXiv page lists no venue, but the paper was published in *Transactions on Machine Learning Research* (TMLR), 2024 (OpenReview id `cSimKw5p6R`). Cite as: Chen, L., Zaharia, M., and Zou, J. (2024). FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance. *TMLR*. arXiv:2305.05176. (The OpenReview page itself could not be rendered — bot check — venue confirmed via MLAnthology TMLR index and the authors' TMLR PDF.) | https://mlanthology.org/tmlr/2024/chen2024tmlr-frugalgpt ; https://arxiv.org/abs/2305.05176 |
| 2 | Conneau et al. (2018) XNLI | OK | — | https://api.crossref.org/works/10.18653/v1/D18-1269 |
| 3 | Cruz Blandón et al. (2025) MEMERAG | OK | Confirmed: ACL 2025 Vol. 1 (Long Papers), pp. 22577–22595, Vienna, July 2025, doi:10.18653/v1/2025.acl-long.1101; six authors exactly as listed. | https://aclanthology.org/2025.acl-long.1101/ |
| 4 | Durkalski et al. (2003) | OK | — | https://api.crossref.org/works/10.1002/sim.1438 |
| 5 | Efron (1979) | OK | — | https://api.crossref.org/works/10.1214/aos/1176344552 |
| 6 | Efron (1987) | OK | — | https://api.crossref.org/works/10.1080/01621459.1987.10478410 |
| 7 | Es et al. (2024) RAGAs | OK | Optional: add address "St. Julian's, Malta". | https://aclanthology.org/2024.eacl-demo.16/ |
| 8 | Field and Welsh (2007) | OK | Crossref journal title is "Journal of the Royal Statistical Society Series B: Statistical Methodology" (bib already uses the Statistical Methodology form; manuscript text shortens it — acceptable). | https://api.crossref.org/works/10.1111/j.1467-9868.2007.00593.x |
| 9 | He, Gao, Chen (2023) DeBERTaV3 | OK | arXiv comment: published at ICLR 2023; ICLR 2023 poster page exists. | https://arxiv.org/abs/2111.09543 ; https://iclr.cc/virtual/2023/poster/11295 |
| 10 | Holm (1979) | OK (add URL) | Vol. 6, No. 2, pp. 65–70 confirmed. **No DOI should be cited**: `10.2307/4615733` (which aggregators such as OpenAlex print) is *not* a registered DOI — doi.org handle API returned HTTP 404 for it (control: `10.1002/sim.1438` resolved normally) and Crossref also returned 404. Add JSTOR stable URL `https://www.jstor.org/stable/4615733`. Caveat: the JSTOR page itself did not render for the fetcher; the stable id 4615733 is corroborated by multiple bibliographic indexes, not by the JSTOR page directly. | https://www.jstor.org/stable/4615733 ; https://doi.org/api/handles/10.2307/4615733 (404) |
| 11 | Honovich et al. (2022) TRUE | OK | — | https://aclanthology.org/2022.naacl-main.287/ |
| 12 | Kish (1965) Survey Sampling | **CORRECTED** | Publisher: **New York: John Wiley & Sons, 1965**. No DOI exists for the book. The 1965 printing predates the ISBN system; the only ISBN is for the **Wiley Classics Library reissue (1995), ISBN 0-471-10949-5 / 978-0-471-10949-5**. The ISBN 0-471-48900-4 suggested by a search query could not be confirmed and should not be used. Suggested: Kish, L. (1965). *Survey Sampling*. New York: John Wiley & Sons. (Reissued 1995, Wiley Classics Library, ISBN 978-0-471-10949-5.) | https://wiley-vch.de/de/fachgebiete/mathematik-und-statistik/survey-sampling-978-0-471-10949-5 ; https://ci.nii.ac.jp/ncid/BA24959002 (1995 ed., "c1965", New York: J. Wiley) ; WorldCat OCLC 256017 (1965, New York: Wiley — listed in search results, page returned 403 to the fetcher) |
| 13 | Laban et al. (2022) SummaC | OK | — | https://aclanthology.org/2022.tacl-1.10/ |
| 14 | Laurer et al. (2024) Political Analysis | OK | Crossref: *Political Analysis* 32(1), 84–100; published online 9 June 2023; issue January 2024; four authors as listed. | https://api.crossref.org/works/10.1017/pan.2023.20 |
| 15 | Liu et al. (2023) G-Eval | OK | (Anthology metadata renders "Gpt-4"; keep "GPT-4" with braces in BibTeX.) | https://aclanthology.org/2023.emnlp-main.153/ |
| 16 | Min et al. (2023) FActScore | OK | — | https://aclanthology.org/2023.emnlp-main.741/ |
| 17 | Niu et al. (2024) RAGTruth | OK | — | https://api.crossref.org/works/10.18653/v1/2024.acl-long.585 |
| 18 | Ong et al. (2024) RouteLLM | **CORRECTED** | Published at **ICLR 2025** under the slightly different title **"RouteLLM: Learning to Route LLMs from Preference Data"** (arXiv title keeps "with"). Cite: Ong, I., Almahairi, A., Wu, V., Chiang, W.-L., Wu, T., Gonzalez, J. E., Kadous, M. W., and Stoica, I. (2025). RouteLLM: Learning to Route LLMs from Preference Data. In *ICLR 2025*. arXiv:2406.18665. | https://proceedings.iclr.cc/paper_files/paper/2025/hash/5503a7c69d48a2f86fc00b3dc09de686-Abstract-Conference.html |
| 19 | Sadvilkar and Neumann (2020) PySBD | OK | — | https://aclanthology.org/2020.nlposs-1.15/ |
| 20 | Verga et al. (2024) Juries | OK | arXiv-only (v2, 1 May 2024); no venue listed. | https://arxiv.org/abs/2404.18796 |
| 21 | Wang et al. (2024) Not Fair Evaluators | OK | — | https://aclanthology.org/2024.acl-long.511/ |
| 22 | Williams et al. (2018) MultiNLI | OK | — | https://aclanthology.org/N18-1101/ |
| 23 | Zha et al. (2023) AlignScore | OK | — | https://aclanthology.org/2023.acl-long.634/ |
| 24 | Zhang et al. (2023) MIRACL | OK | — | https://aclanthology.org/2023.tacl-1.63/ |
| 25 | Zheng et al. (2023) MT-Bench | OK | Optional: add "Advances in Neural Information Processing Systems 36". Pages are not shown on the proceedings page. | https://proceedings.neurips.cc/paper_files/paper/2023/hash/91f18a1287b398d378ef22505bf41832-Abstract.html |
| 26 | Laurer mDeBERTa model card (bib only) | Not re-checked | Bib-only entry; no change proposed. | (huggingface.co model card, per bib) |

**Totals (25 printed references + 1 bib-only model card):** 22 OK (Holm with an added stable URL), **3 CORRECTED** (FrugalGPT venue; RouteLLM venue + title; Kish publisher/ISBN), **0 UNVERIFIED** among printed references (Holm's JSTOR id is corroborated by indexes rather than the rendered JSTOR page). The model-card entry was not re-checked.

---

## Section B. Prior work by area (all verified on a primary page)

### B.a RAG hallucination detection

1. **Saad-Falcon, J., Khattab, O., Potts, C., and Zaharia, M. (2024).** ARES: An Automated Evaluation Framework for Retrieval-Augmented Generation Systems. *Proc. NAACL 2024 (Vol. 1: Long Papers)*, pp. 338–354. doi:10.18653/v1/2024.naacl-long.20. — https://aclanthology.org/2024.naacl-long.20/
   Fine-tunes small judges on synthetic data to score context relevance, answer faithfulness and answer relevance, and uses a few hundred human labels with a statistical correction (prediction-powered inference) for judge error. *Relation:* a single faithfulness judge per dimension; no failure-type routing.
2. **Ravi, S. S., Mielczarek, B., Kannappan, A., Kiela, D., and Qian, R. (2024).** Lynx: An Open Source Hallucination Evaluation Model. arXiv:2407.08488. — https://arxiv.org/abs/2407.08488
   A hallucination-detection LLM for RAG targeting information "unsupported by or contradicts the retrieved context", plus the HaluBench benchmark (~15k samples). *Relation:* names both of our failure types but detects them with one fine-tuned model, not with routed prompts.
3. **Belyi, M., Friel, R., Shao, S., and Sanyal, A. (2025).** Luna: A Lightweight Evaluation Model to Catch Language Model Hallucinations with High Accuracy and Low Cost. *Proc. COLING 2025: Industry Track*, pp. 398–409. — https://aclanthology.org/2025.coling-industry.34/
   A DeBERTa-large encoder fine-tuned for RAG hallucination detection, reported to outperform GPT-3.5 and commercial frameworks at lower cost. *Relation:* an encoder replaces the LLM judge; we instead use an encoder (NLI) only to route an LLM judge.
4. **Kovács, Á., and Recski, G. (2025).** LettuceDetect: A Hallucination Detection Framework for RAG Applications. arXiv:2502.17125. — https://arxiv.org/abs/2502.17125
   ModernBERT token classifier trained on RAGTruth; reports 79.22% example-level F1 on RAGTruth. *Relation:* RAGTruth-trained detector; no LLM judge.
5. **Jacovi, A., Wang, A., Alberti, C., et al. (2025).** The FACTS Grounding Leaderboard: Benchmarking LLMs' Ability to Ground Responses to Long-Form Input. arXiv:2501.03200. — https://arxiv.org/abs/2501.03200
   Benchmark where automated judges check, in two phases, request fulfilment and full grounding in a document of up to 32k tokens; scores aggregate several judge models to reduce bias. *Relation:* LLM-judge grounding evaluation with multi-judge aggregation, not prompt routing.
6. **Yu, B., Zhang, Y., Lin, L., Briand, L., and Muñoz, E. (2026).** Retromorphic Testing with Hierarchical Verification for Hallucination Detection in RAG (RT4CHART). arXiv:2603.27752 (v2, July 2026; no venue listed). — https://arxiv.org/abs/2603.27752
   Decomposes answers into claims, verifies local-to-global, and labels each claim entailed / contradicted / baseless; evaluated on RAGTruth++ (408) and a re-annotated RAGTruth-Enhance (2,675). Per the paper's HTML (Table 2), the global-verification prompt is chosen by the local label (Nic → "confirm baseless or revise"; Con → "confirm contradiction or revise"), with one LLM (GPT-4o mini by default). **Closest prior work found** (see Section C). Not peer-reviewed.

*Not included:* Vectara HHEM and TruLens groundedness (no peer-reviewed or arXiv paper verified; can be cited as software/model cards if needed).

### B.b NLI-based / model-based factual-consistency evaluation

(SummaC, TRUE and AlignScore are already cited and verified in Section A.)

1. **Kryscinski, W., McCann, B., Xiong, C., and Socher, R. (2020).** Evaluating the Factual Consistency of Abstractive Text Summarization (FactCC). *Proc. EMNLP 2020*, pp. 9332–9346. doi:10.18653/v1/2020.emnlp-main.750. — https://aclanthology.org/2020.emnlp-main.750/
   Weakly supervised consistency classifier trained on rule-based transformations; reported to outperform models trained on NLI and fact-checking data. *Relation:* sentence-level consistency classification; motivates NLI-like signals but is used as a judge.
2. **Fabbri, A., Wu, C.-S., Liu, W., and Xiong, C. (2022).** QAFactEval: Improved QA-Based Factual Consistency Evaluation for Summarization. *Proc. NAACL 2022*, pp. 2587–2601. doi:10.18653/v1/2022.naacl-main.187. — https://aclanthology.org/2022.naacl-main.187/
   Compares entailment- vs QA-based metrics; QAFactEval surpasses the best entailment metric on SummaC, and combining both helps further. *Relation:* evidence that NLI is one of several complementary signals.
3. **Tang, L., Laban, P., and Durrett, G. (2024).** MiniCheck: Efficient Fact-Checking of LLMs on Grounding Documents. *Proc. EMNLP 2024*, pp. 8818–8847. doi:10.18653/v1/2024.emnlp-main.499. — https://aclanthology.org/2024.emnlp-main.499/
   Small checkers trained on GPT-4-synthesised hard errors match GPT-4 accuracy on the LLM-AggreFact benchmark. *Relation:* a cheap model as the verifier itself; ours uses a cheap model only as a router.

### B.c LLM-as-a-judge reliability

(Zheng et al. 2023, Wang et al. 2024, Verga et al. 2024, Liu et al. 2023 already cited.)

1. **Gu, J., Jiang, X., Shi, Z., et al. (2024).** A Survey on LLM-as-a-Judge. arXiv:2411.15594 (v6, Oct 2025; no venue listed). — https://arxiv.org/abs/2411.15594
   Survey organised around "how can reliable LLM-as-a-Judge systems be built", covering consistency, bias mitigation and reliability evaluation.
2. **Thakur, A. S., Choudhary, K., Ramayapally, V. S., Vaidyanathan, S., and Hupkes, D. (2025).** Judging the Judges: Evaluating Alignment and Vulnerabilities in LLMs-as-Judges. *Proc. Fourth Workshop on Generation, Evaluation and Metrics (GEM²)*, pp. 404–430. — https://aclanthology.org/2025.gem-1.33/ (arXiv:2406.12624)
   Thirteen judges vs. humans; only the largest align reasonably; judges are sensitive to prompt complexity and length and tend toward leniency; percent agreement alone is insufficient. *Relation:* supports our use of balanced accuracy and our concern that prompt changes shift operating points.
3. **Tan, S., Zhuang, S., Montgomery, K., Tang, W. Y., Cuadron, A., Wang, C., Popa, R. A., and Stoica, I. (2025).** JudgeBench: A Benchmark for Evaluating LLM-based Judges. *ICLR 2025*. arXiv:2410.12784. — https://arxiv.org/abs/2410.12784
   Objective-correctness pairs on which strong judges (e.g., GPT-4o) score only slightly above chance.
4. **Shi, L., Ma, C., Liang, W., Diao, X., Ma, W., and Vosoughi, S. (2025).** Judging the Judges: A Systematic Study of Position Bias in LLM-as-a-Judge. *AACL-IJCNLP 2025* (per arXiv comment). arXiv:2406.07791. — https://arxiv.org/abs/2406.07791
   Position bias across 15 judges and >150k instances; varies by judge and task. (Venue taken from arXiv comment; Anthology page not checked.)
5. **Panickssery, A., Bowman, S. R., and Feng, S. (2024).** LLM Evaluators Recognize and Favor Their Own Generations. *NeurIPS 2024* (Advances in Neural Information Processing Systems 37). — https://papers.nips.cc/paper_files/paper/2024/hash/7f1f0218e45f5414c79c0679633e47bc-Abstract-Conference.html (arXiv:2404.13076)
   Self-preference bias linked to self-recognition. *Relation:* relevant because each judge also evaluates; note whether judges overlap with MEMERAG/RAGTruth generators.
6. **Jung, J., Brahman, F., and Choi, Y. (2025).** Trust or Escalate: LLM Judges with Provable Guarantees for Human Agreement. *ICLR 2025*. arXiv:2407.18370. — https://proceedings.iclr.cc/paper_files/paper/2025/hash/08dabd5345b37fffcbe335bd578b15a0-Abstract-Conference.html
   Selective evaluation with a confidence threshold calibrated for guaranteed human agreement; Cascaded Selective Evaluation escalates from cheaper to stronger judges when confidence is insufficient. *Relation:* confidence-based routing between *models*; ours routes between *prompts* on an external NLI signal and does not abstain.

### B.d Routing, mixtures of prompts, fine-grained / type-specific verification

(FrugalGPT and RouteLLM already cited; see corrections in Section A.)

1. **Wang, R., An, S., Cheng, M., Zhou, T., Hwang, S. J., and Hsieh, C.-J. (2024).** One Prompt is not Enough: Automated Construction of a Mixture-of-Expert Prompts. *Proc. ICML 2024*, PMLR 235:50043–50064. — https://proceedings.mlr.press/v235/wang24b.html
   Partitions the input space into regions, each with its own instruction + demos ("expert"); routes a test query to the expert with the closest demos. *Relation:* the closest general precedent for routing inputs to different prompts for one model; routing signal is embedding similarity, tasks are generic instruction tasks, not factuality judging.
2. **Mishra, A., Asai, A., Balachandran, V., Wang, Y., Neubig, G., Tsvetkov, Y., and Hajishirzi, H. (2024).** Fine-grained Hallucination Detection and Editing for Language Models (FAVA). *COLM 2024*. arXiv:2401.06855. — https://arxiv.org/abs/2401.06855
   Proposes a hallucination taxonomy, FavaBench (~1k fine-grained human judgments) and FAVA, a retrieval-augmented LM trained to detect and edit typed hallucinations. *Relation:* type-aware detection by a single trained model, not routing to type-specific prompts.
3. **Ji, Z., Gu, Y., Zhang, W., Lyu, C., Lin, D., and Chen, K. (2024).** ANAH: Analytical Annotation of Hallucinations in Large Language Models. *Proc. ACL 2024 (Vol. 1)*, pp. 8135–8158. doi:10.18653/v1/2024.acl-long.442. — https://aclanthology.org/2024.acl-long.442/
   Sentence-level annotation with reference fragment, hallucination type and correction (~12k sentences). *Relation:* sentence-level, typed labels (analogous to our ANI/CON split), used to train a generative annotator.
4. **Yu et al. (2026) RT4CHART** — see B.a.6; label-conditioned verification prompts in RAG.
5. **Zhu, B., Xie, Y., and Rao, Y. (2026).** Stopping and Routing LLM Judge Panels. arXiv:2608.19802 (comment: accepted at WISE 2026). — https://arxiv.org/abs/2608.19802
   Treats judge-panel design as role-conditioned allocation over an audit set: drop redundant judges, add complements, "route specialists to the slices where they help", stop when validation gain is small. *Relation:* routing among judges/verifiers by data slice; not RAG-factuality-specific; different models/judges rather than prompts of one model. Not verified in the WISE proceedings.
6. **Liu, H., Xue, Z., Wang, Z., Mu, J., Ma, Z., Feng, S., and Li, L. (2026).** Decision Models as Judges for Hallucination Detection. arXiv:2610.37229 (v1, 27 Oct 2026; no venue). — https://arxiv.org/abs/2610.37229
   Compares classifier-style "decision models" with a generative judge across five hallucination types; results differ by type; a confidence cascade of decision models helps on three types. *Relation:* type-dependent judge performance and cascades; selects among models, not prompts; very recent, unreviewed.

### B.e Verifier reliability / self-verification

1. **Huang, J., Chen, X., Mishra, S., Zheng, H. S., Yu, A. W., Song, X., and Zhou, D. (2024).** Large Language Models Cannot Self-Correct Reasoning Yet. *ICLR 2024*. arXiv:2310.01798. — https://proceedings.iclr.cc/paper_files/paper/2024/hash/8b4add8b0aa8749d80a34ca5d941c355-Abstract-Conference.html
   Without external feedback, LLMs struggle to self-correct reasoning and sometimes get worse. *Relation:* our specialist verdict is a same-model second opinion that *replaces* the first; this literature predicts such replacement can hurt.
2. **Dhuliawala, S., Komeili, M., Xu, J., Raileanu, R., Li, X., Celikyilmaz, A., and Weston, J. (2024).** Chain-of-Verification Reduces Hallucination in Large Language Models. *Findings of ACL 2024*, pp. 3563–3578. doi:10.18653/v1/2024.findings-acl.212. — https://aclanthology.org/2024.findings-acl.212/
   Draft → plan verification questions → answer them independently → revise. *Relation:* positive evidence for structured same-model verification (in generation, not judging).
3. **Kamoi, R., Zhang, Y., Zhang, N., Han, J., and Zhang, R. (2024).** When Can LLMs Actually Correct Their Own Mistakes? A Critical Survey of Self-Correction of LLMs. *TACL* 12, 1417–1440. doi:10.1162/tacl_a_00713. — https://aclanthology.org/2024.tacl-1.78/
   Finds no prior work demonstrating successful self-correction with prompted-LLM feedback in general tasks; reliable external feedback helps; flags unfair evaluations. *Relation:* supports pre-specified, same-model, fair comparisons like ours.
4. **Stechly, K., Valmeekam, K., and Kambhampati, S. (2025).** On the Self-Verification Limitations of Large Language Models on Reasoning and Planning Tasks. *ICLR 2025*. arXiv:2402.08115. — https://iclr.cc/virtual/2025/poster/31014
   Reports performance collapse with self-critique and gains with sound external verifiers.
5. **Qi, S., Cao, R., He, Y., and Yuan, Z. (2025).** Evaluating LLMs' Assessment of Mixed-Context Hallucination Through the Lens of Summarization. *Findings of ACL 2025*, pp. 16480–16503. doi:10.18653/v1/2025.findings-acl.847. — https://aclanthology.org/2025.findings-acl.847/
   LLM judges' intrinsic knowledge biases hallucination judgments, most harmfully for factual hallucinations. *Relation:* evidence that judge prompting/knowledge shifts verdicts on support-vs-added-information decisions. (A search summary stated that CoT made judges label more factual hallucinations as non-hallucinated; I did not confirm this on the landing page — do not cite that detail without reading the PDF.)

---

## Section C. Closest-prior-work comparison

| Paper | Signal used for routing / selection | What is routed / specialised | Same-model prompts vs different models | Evaluated on RAG factuality? | Relation to FAJC-RAG |
|---|---|---|---|---|---|
| **RT4CHART** (Yu et al., 2026, arXiv:2603.27752) | Local chunk-level labels (Ent/Con/Nic) produced **by the LLM judge itself**, OR-joined | Claims → label-specific global-verification prompts (confirm baseless / confirm contradiction / confirm entailment, each may revise) | Same LLM, different prompts | Yes (RAGTruth++ / RAGTruth-Enhance; QA, summ., data-to-text) | Closest: type-conditioned second-stage prompts for baseless vs contradiction in RAG. Differs: routing signal is the LLM's own first pass, not an external NLI model + learned router; claim-level, not human sentence labels; English; reports gains; not pre-registered; preprint. |
| **Mixture-of-Prompts** (Wang et al., ICML 2024) | Embedding similarity to expert demo clusters | Input query → region-specific instruction + demos | Same model, different prompts | No (generic instruction tasks) | Same-model prompt routing; not factuality judging, no failure-type semantics. |
| **Trust or Escalate** (Jung et al., ICLR 2025) | Judge confidence (Simulated Annotators) vs calibrated threshold | Pairwise judgment → abstain or escalate to stronger judge | Different models | No (pairwise preference, e.g. Chatbot Arena) | Confidence-gated routing of judgments; ours routes by external NLI signal and always replaces, no abstention. |
| **Stopping and Routing LLM Judge Panels** (Zhu et al., 2026) | Audit-set estimated judge role per predefined data slice | Instances in a slice → specialist judges | Different judges/verifiers | Includes summarization audits; not RAG-specific | Routing specialists by slice; no NLI signal; panel composition, not replacement of one judge's verdict. |
| **Decision Models as Judges** (Liu et al., 2026) | Decision-model label probability (confidence cascade) | Items across 5 hallucination types → cascade of decision models / generative judge | Different models | Partly (context-inconsistency type among others) | Type-dependent judge performance; model cascade, not same-model prompts. |
| **FrugalGPT** (Chen et al., TMLR 2024) / **RouteLLM** (Ong et al., ICLR 2025) | Learned scorer / preference-trained router | Query → cheaper vs stronger LLM | Different models | No | Cost-quality model routing; already cited. |
| **FAVA** (Mishra et al., COLM 2024); **ANAH** (Ji et al., ACL 2024) | — (no routing) | Typed hallucination detection by one trained model | Single fine-tuned model | Partly (retrieval-augmented detection; ANAH: generative QA) | Typed labels, but no routing to type-specific prompts. |
| **Lynx**, **Luna**, **LettuceDetect**, **MiniCheck** | — | Single detector / checker | Single fine-tuned model | Yes (RAG / grounding) | Cheap models used *as the judge*; FAJC-RAG uses the cheap NLI model only to *route*. |

---

## Section D. Search log (2026-11-21)

All queries run with the WebSearch tool on 2026-11-21 (US index), followed by primary-page fetches listed in Sections A–B.

Searches aimed at directly equivalent work (NLI- or cheap-signal routing of RAG/factuality judgments to failure-type-specific prompts/verifiers):

1. `NLI model route hallucination detection LLM verifier specialized prompt contradiction unsupported RAG` (extended) — practitioner blogs only; no peer-reviewed match.
2. `cascade NLI then LLM judge factual consistency cost-effective hallucination detection escalate uncertain cases` (extended) — found Decision Models as Judges (2610.37229), JEV-as-a-Judge (2609.26550; model-confidence cascade, not considered close), Trust or Escalate; the search summary itself stated no head-to-head NLI→LLM-judge study was found.
3. `hallucination type-specific verifier prompts router "contradiction" "baseless" RAGTruth fine-grained LLM judge` (extended) — found RT4CHART (2603.27752).
4. `arXiv error-type-aware routing LLM evaluator specialized prompts faithfulness intrinsic extrinsic hallucination` (extended) — no match.
5. `NLI-guided LLM verification hallucination detection entailment contradiction neutral scores select prompt grounding claims arXiv` (extended) — found HalluCounter (2503.04615; NLI-type consistency features into a classifier, no prompt routing; not included) and other NLI-scoring papers; no paper using NLI scores to select prompts.
6. `mixture of expert prompts LLM-as-a-judge specialized evaluator per error category routing classifier` (extended) — no judge-routing match.
7. `"judge routing" OR "routing LLM judges" select judge or rubric per instance learned router evaluation reliability` (extended) — found Stopping and Routing LLM Judge Panels (2608.19802).
8. `two-stage hallucination detection NLI filter then LLM verification RAG faithfulness claim-level ACL EMNLP 2024 2025` (extended) — software/blog pipelines (LongTracer, HaluGate) only; no peer-reviewed match.
9. `site:aclanthology.org hallucination detection type-specific prompts conflicting unsupported retrieval-augmented generation verifier` (extended) — found ANAH, Luna; no routing match.
10. `LLM judge different prompts per hallucination type same model specialist prompt hurts accuracy factuality verification negative result` (extended) — found Qi et al. Findings ACL 2025; no direct test of per-type specialist prompts vs a single prompt for the same judge.
11. `MEMERAG multilingual faithfulness LLM judge improvement prompting cited by 2025 2026 sentence-level` — no follow-up work on MEMERAG judge routing found.

Supporting/verification searches: Kish 1965 publisher/ISBN; Holm JSTOR 4615733; RouteLLM ICLR 2025; FrugalGPT TMLR; Zheng NeurIPS 2023; DeBERTaV3 ICLR 2023; Panickssery NeurIPS 2024; Mixture-of-Prompts ICML 2024; Kamoi TACL 2024; Stechly ICLR 2025; Trust or Escalate ICLR 2025.

**Limitations of the search:** a web search engine (not Semantic Scholar / Google Scholar citation graphs) was used; no forward-citation search of RAGTruth or MEMERAG was possible; industry tools (e.g., Vectara HHEM, TruLens, Patronus, Galileo) were not reviewed beyond search snippets; non-English literature was not searched. The absence statement below is therefore limited to these queries.

---

## Section E. Proposed replacement text for manuscript §2 and BibTeX

### E.1 Proposed §2 Related work

**RAG hallucination detection.** RAGTruth (Niu et al., 2024) provides word-level hallucination annotations, distinguishing conflicting from baseless content, for responses from six generators across QA, data-to-text and summarisation; MEMERAG (Cruz Blandón et al., 2025) provides native-language, sentence-level faithfulness annotations for five languages built on MIRACL (Zhang et al., 2023). Detection methods range from LLM-judge frameworks to small trained detectors. RAGAs (Es et al., 2024) and ARES (Saad-Falcon et al., 2024) score faithfulness with prompted or fine-tuned judges, the latter correcting judge error with a small human-labelled set; FACTS Grounding (Jacovi et al., 2025) aggregates several judge models. Lynx (Ravi et al., 2024) fine-tunes an LLM to detect content that is unsupported by or contradicts the context, while Luna (Belyi et al., 2025) and LettuceDetect (Kovács and Recski, 2025) use encoders trained for RAG hallucination detection. FActScore (Min et al., 2023) evaluates long-form factual precision with atomic facts. These methods use one detector or one judge prompt per decision; FAJC-RAG keeps a single LLM judge and changes only which prompt it receives.

**NLI-based factual-consistency evaluation.** Entailment models are an established family of consistency checkers. FactCC (Kryscinski et al., 2020) trained a weakly supervised consistency classifier; SummaC (Laban et al., 2022) applied sentence-level NLI to summaries; TRUE (Honovich et al., 2022) re-evaluated NLI- and QA-based metrics across tasks; QAFactEval (Fabbri et al., 2022) showed that QA- and entailment-based metrics are complementary; AlignScore (Zha et al., 2023) and MiniCheck (Tang et al., 2024) train dedicated alignment or fact-checking models, the latter matching GPT-4 on grounding benchmarks at much lower cost. In all of these, the NLI-style model is the judge. We use an off-the-shelf multilingual NLI checkpoint (Laurer et al., 2024; He et al., 2023; Williams et al., 2018; Conneau et al., 2018) only as a source of features for a router, and leave the verdict to the LLM.

**LLM-as-a-judge reliability.** LLM judges show position, verbosity and self-enhancement biases (Zheng et al., 2023; Wang et al., 2024; Shi et al., 2025), favour their own generations (Panickssery et al., 2024), are sensitive to prompt complexity and length and tend toward leniency (Thakur et al., 2025), and can perform near chance on hard objective pairs (Tan et al., 2025); Gu et al. (2024) survey methods for improving judge reliability. Proposed remedies include chain-of-thought form filling (Liu et al., 2023), juries of diverse models (Verga et al., 2024) and selective evaluation that abstains or escalates to a stronger judge when confidence is low (Jung et al., 2025). Our study does not aggregate or escalate across models; it compares each judge with a routed version of itself.

**Routing, mixtures of prompts and type-specific verification.** Model routing trades cost against quality by sending queries to cheaper or stronger LLMs (Chen et al., 2024; Ong et al., 2025). Within a single model, Mixture-of-Prompts (Wang et al., 2024) routes each input to a region-specific instruction and demonstrations selected by embedding similarity. Fine-grained hallucination work defines typed errors and trains single models to detect them (Mishra et al., 2024; Ji et al., 2024). The closest design we found is RT4CHART (Yu et al., 2026, preprint), which, for RAG answers, selects a second-stage verification prompt for each claim (confirm baseless, confirm contradiction, or confirm entailment) from the same LLM's own first-pass chunk-level labels, and reports gains on re-annotated RAGTruth subsets. Recent preprints also route specialist judges to data slices (Zhu et al., 2026) or cascade classifier-style judges by hallucination type (Liu et al., 2026). FAJC-RAG differs from these in that the routing signal is an external NLI model with a learned router, the routed sentence's specialist verdict replaces the vanilla verdict of the same judge, and the evaluation is pre-specified and multilingual.

**Reliability of verifiers and self-verification.** Asking a model to check or revise its own output does not reliably help: without external feedback, LLMs often fail to self-correct reasoning and can get worse (Huang et al., 2024; Stechly et al., 2025), and a critical survey finds no prior evidence of successful self-correction with prompted-LLM feedback on general tasks (Kamoi et al., 2024). Structured verification can help in generation (Dhuliawala et al., 2024), and judges' own knowledge can bias hallucination verdicts (Qi et al., 2025). A specialist prompt in FAJC-RAG is a second, differently framed query to the same model whose verdict overrides the first; this literature gives reason to expect that such a replacement can shift a judge's operating point without improving discrimination.

**Positioning.** We do not propose a new detector or claim that failure-type routing is new: label-conditioned verification prompts (Yu et al., 2026), same-model prompt mixtures (Wang et al., 2024) and confidence-based judge escalation (Jung et al., 2025) all precede this work. In the sources we searched (Section D of `related_work_review_v0_4.md`), we are not aware of a study that uses an external NLI signal and a learned router to send RAG answer sentences to failure-type-specific prompts of the same LLM judge and evaluates the result against that judge's vanilla verdict under a pre-specified protocol. Our contribution is an audited empirical evaluation of one such design, whose primary result is negative.

*(Note for authors: the "not aware of" sentence is supported only by the eleven queries in Section D; re-run a forward-citation search of RAGTruth, MEMERAG and RT4CHART on Semantic Scholar before submission.)*

### E.2 Proposed BibTeX for new / corrected references

```bibtex
% ---- corrections to existing entries ----
@article{chen-etal-2024-frugalgpt,
  title   = {{FrugalGPT}: How to Use Large Language Models While Reducing Cost and Improving Performance},
  author  = {Chen, Lingjiao and Zaharia, Matei and Zou, James},
  journal = {Transactions on Machine Learning Research},
  year    = {2024},
  url     = {https://openreview.net/forum?id=cSimKw5p6R},
  eprint  = {2305.05176}, archivePrefix = {arXiv}
}
@inproceedings{ong-etal-2025-routellm,
  title     = {{RouteLLM}: Learning to Route {LLM}s from Preference Data},
  author    = {Ong, Isaac and Almahairi, Amjad and Wu, Vincent and Chiang, Wei-Lin and Wu, Tianhao and Gonzalez, Joseph E. and Kadous, M. Waleed and Stoica, Ion},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2025},
  eprint    = {2406.18665}, archivePrefix = {arXiv}
}
@book{kish-1965-survey,
  title     = {Survey Sampling},
  author    = {Kish, Leslie},
  year      = {1965},
  publisher = {John Wiley \& Sons},
  address   = {New York},
  note      = {Reissued 1995 in the Wiley Classics Library, ISBN 978-0-471-10949-5}
}
@article{holm-1979-simple,
  title   = {A Simple Sequentially Rejective Multiple Test Procedure},
  author  = {Holm, Sture},
  journal = {Scandinavian Journal of Statistics},
  volume  = {6}, number = {2}, pages = {65--70}, year = {1979},
  url     = {https://www.jstor.org/stable/4615733}
}

% ---- new entries ----
@inproceedings{saadfalcon-etal-2024-ares,
  title = {{ARES}: An Automated Evaluation Framework for Retrieval-Augmented Generation Systems},
  author = {Saad-Falcon, Jon and Khattab, Omar and Potts, Christopher and Zaharia, Matei},
  booktitle = {Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers)},
  pages = {338--354}, year = {2024}, publisher = {Association for Computational Linguistics},
  doi = {10.18653/v1/2024.naacl-long.20}
}
@misc{ravi-etal-2024-lynx,
  title = {Lynx: An Open Source Hallucination Evaluation Model},
  author = {Ravi, Selvan Sunitha and Mielczarek, Bartosz and Kannappan, Anand and Kiela, Douwe and Qian, Rebecca},
  year = {2024}, eprint = {2407.08488}, archivePrefix = {arXiv}
}
@inproceedings{belyi-etal-2025-luna,
  title = {Luna: A Lightweight Evaluation Model to Catch Language Model Hallucinations with High Accuracy and Low Cost},
  author = {Belyi, Masha and Friel, Robert and Shao, Shuai and Sanyal, Atindriyo},
  booktitle = {Proceedings of the 31st International Conference on Computational Linguistics: Industry Track},
  pages = {398--409}, year = {2025}, publisher = {Association for Computational Linguistics},
  url = {https://aclanthology.org/2025.coling-industry.34/}
}
@misc{kovacs-recski-2025-lettucedetect,
  title = {{LettuceDetect}: A Hallucination Detection Framework for {RAG} Applications},
  author = {Kov{\'a}cs, {\'A}d{\'a}m and Recski, G{\'a}bor},
  year = {2025}, eprint = {2502.17125}, archivePrefix = {arXiv}
}
@misc{jacovi-etal-2025-facts,
  title = {The {FACTS} Grounding Leaderboard: Benchmarking {LLM}s' Ability to Ground Responses to Long-Form Input},
  author = {Jacovi, Alon and Wang, Andrew and Alberti, Chris and Tao, Connie and Lipovetz, Jon and Olszewska, Kate and Haas, Lukas and Liu, Michelle and Keating, Nate and Bloniarz, Adam and Saroufim, Carl and Fry, Corey and Marcus, Dror and Kukliansky, Doron and Tomar, Gaurav Singh and Swirhun, James and Xing, Jinwei and Wang, Lily and Gurumurthy, Madhu and Aaron, Michael and Ambar, Moran and Fellinger, Rachana and Wang, Rui and Zhang, Zizhao and Goldshtein, Sasha and Das, Dipanjan},
  year = {2025}, eprint = {2501.03200}, archivePrefix = {arXiv}
}
@misc{yu-etal-2026-rt4chart,
  title = {Retromorphic Testing with Hierarchical Verification for Hallucination Detection in {RAG}},
  author = {Yu, Boxi and Zhang, Yuzhong and Lin, Liting and Briand, Lionel and Mu{\~n}oz, Emir},
  year = {2026}, eprint = {2603.27752}, archivePrefix = {arXiv}, doi = {10.48550/arXiv.2603.27752}
}
@inproceedings{kryscinski-etal-2020-evaluating,
  title = {Evaluating the Factual Consistency of Abstractive Text Summarization},
  author = {Kryscinski, Wojciech and McCann, Bryan and Xiong, Caiming and Socher, Richard},
  booktitle = {Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP)},
  pages = {9332--9346}, year = {2020}, publisher = {Association for Computational Linguistics},
  doi = {10.18653/v1/2020.emnlp-main.750}
}
@inproceedings{fabbri-etal-2022-qafacteval,
  title = {{QAF}act{E}val: Improved {QA}-Based Factual Consistency Evaluation for Summarization},
  author = {Fabbri, Alexander and Wu, Chien-Sheng and Liu, Wenhao and Xiong, Caiming},
  booktitle = {Proceedings of the 2022 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies},
  pages = {2587--2601}, year = {2022}, publisher = {Association for Computational Linguistics},
  doi = {10.18653/v1/2022.naacl-main.187}
}
@inproceedings{tang-etal-2024-minicheck,
  title = {{M}ini{C}heck: Efficient Fact-Checking of {LLM}s on Grounding Documents},
  author = {Tang, Liyan and Laban, Philippe and Durrett, Greg},
  booktitle = {Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing},
  pages = {8818--8847}, year = {2024}, publisher = {Association for Computational Linguistics},
  doi = {10.18653/v1/2024.emnlp-main.499}
}
@misc{gu-etal-2024-survey,
  title = {A Survey on {LLM}-as-a-Judge},
  author = {Gu, Jiawei and Jiang, Xuhui and Shi, Zhichao and Tan, Hexiang and Zhai, Xuehao and Xu, Chengjin and Li, Wei and Shen, Yinghan and Ma, Shengjie and Liu, Honghao and Wang, Saizhuo and Zhang, Kun and Wang, Yuanzhuo and Gao, Wen and Ni, Lionel and Guo, Jian},
  year = {2024}, eprint = {2411.15594}, archivePrefix = {arXiv}
}
@inproceedings{thakur-etal-2025-judging,
  title = {Judging the Judges: Evaluating Alignment and Vulnerabilities in {LLM}s-as-Judges},
  author = {Thakur, Aman Singh and Choudhary, Kartik and Ramayapally, Venkat Srinik and Vaidyanathan, Sankaran and Hupkes, Dieuwke},
  booktitle = {Proceedings of the Fourth Workshop on Generation, Evaluation and Metrics (GEM{\texttwosuperior})},
  pages = {404--430}, year = {2025}, publisher = {Association for Computational Linguistics},
  url = {https://aclanthology.org/2025.gem-1.33/}
}
@inproceedings{tan-etal-2025-judgebench,
  title = {{JudgeBench}: A Benchmark for Evaluating {LLM}-based Judges},
  author = {Tan, Sijun and Zhuang, Siyuan and Montgomery, Kyle and Tang, William Y. and Cuadron, Alejandro and Wang, Chenguang and Popa, Raluca Ada and Stoica, Ion},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year = {2025}, eprint = {2410.12784}, archivePrefix = {arXiv}
}
@inproceedings{shi-etal-2025-position,
  title = {Judging the Judges: A Systematic Study of Position Bias in {LLM}-as-a-Judge},
  author = {Shi, Lin and Ma, Chiyu and Liang, Wenhua and Diao, Xingjian and Ma, Weicheng and Vosoughi, Soroush},
  booktitle = {Proceedings of AACL-IJCNLP 2025},
  year = {2025}, eprint = {2406.07791}, archivePrefix = {arXiv},
  note = {Venue from arXiv comment; Anthology ID/pages not yet checked}
}
@inproceedings{panickssery-etal-2024-self,
  title = {{LLM} Evaluators Recognize and Favor Their Own Generations},
  author = {Panickssery, Arjun and Bowman, Samuel R. and Feng, Shi},
  booktitle = {Advances in Neural Information Processing Systems 37 (NeurIPS 2024)},
  year = {2024}, eprint = {2404.13076}, archivePrefix = {arXiv}
}
@inproceedings{jung-etal-2025-trust,
  title = {Trust or Escalate: {LLM} Judges with Provable Guarantees for Human Agreement},
  author = {Jung, Jaehun and Brahman, Faeze and Choi, Yejin},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year = {2025}, eprint = {2407.18370}, archivePrefix = {arXiv}
}
@inproceedings{wang-etal-2024-mop,
  title = {One Prompt is not Enough: Automated Construction of a Mixture-of-Expert Prompts},
  author = {Wang, Ruochen and An, Sohyun and Cheng, Minhao and Zhou, Tianyi and Hwang, Sung Ju and Hsieh, Cho-Jui},
  booktitle = {Proceedings of the 41st International Conference on Machine Learning},
  series = {Proceedings of Machine Learning Research}, volume = {235},
  pages = {50043--50064}, year = {2024}
}
@inproceedings{mishra-etal-2024-fava,
  title = {Fine-grained Hallucination Detection and Editing for Language Models},
  author = {Mishra, Abhika and Asai, Akari and Balachandran, Vidhisha and Wang, Yizhong and Neubig, Graham and Tsvetkov, Yulia and Hajishirzi, Hannaneh},
  booktitle = {Conference on Language Modeling (COLM)},
  year = {2024}, eprint = {2401.06855}, archivePrefix = {arXiv}
}
@inproceedings{ji-etal-2024-anah,
  title = {{ANAH}: Analytical Annotation of Hallucinations in Large Language Models},
  author = {Ji, Ziwei and Gu, Yuzhe and Zhang, Wenwei and Lyu, Chengqi and Lin, Dahua and Chen, Kai},
  booktitle = {Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  pages = {8135--8158}, year = {2024}, publisher = {Association for Computational Linguistics},
  doi = {10.18653/v1/2024.acl-long.442}
}
@misc{zhu-etal-2026-panels,
  title = {Stopping and Routing {LLM} Judge Panels},
  author = {Zhu, Bin and Xie, Yi and Rao, Yanghui},
  year = {2026}, eprint = {2608.19802}, archivePrefix = {arXiv},
  note = {arXiv comment: accepted at WISE 2026}
}
@misc{liu-etal-2026-decision,
  title = {Decision Models as Judges for Hallucination Detection},
  author = {Liu, Haozheng and Xue, Zhaoqian and Wang, Zhongyin and Mu, Junting and Ma, Zihui and Feng, Shuya and Li, Lingyao},
  year = {2026}, eprint = {2610.37229}, archivePrefix = {arXiv}
}
@inproceedings{huang-etal-2024-selfcorrect,
  title = {Large Language Models Cannot Self-Correct Reasoning Yet},
  author = {Huang, Jie and Chen, Xinyun and Mishra, Swaroop and Zheng, Huaixiu Steven and Yu, Adams Wei and Song, Xinying and Zhou, Denny},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year = {2024}, eprint = {2310.01798}, archivePrefix = {arXiv}
}
@inproceedings{dhuliawala-etal-2024-cove,
  title = {Chain-of-Verification Reduces Hallucination in Large Language Models},
  author = {Dhuliawala, Shehzaad and Komeili, Mojtaba and Xu, Jing and Raileanu, Roberta and Li, Xian and Celikyilmaz, Asli and Weston, Jason},
  booktitle = {Findings of the Association for Computational Linguistics: ACL 2024},
  pages = {3563--3578}, year = {2024}, publisher = {Association for Computational Linguistics},
  doi = {10.18653/v1/2024.findings-acl.212}
}
@article{kamoi-etal-2024-selfcorrection,
  title = {When Can {LLM}s Actually Correct Their Own Mistakes? A Critical Survey of Self-Correction of {LLM}s},
  author = {Kamoi, Ryo and Zhang, Yusen and Zhang, Nan and Han, Jiawei and Zhang, Rui},
  journal = {Transactions of the Association for Computational Linguistics},
  volume = {12}, pages = {1417--1440}, year = {2024},
  doi = {10.1162/tacl_a_00713}
}
@inproceedings{stechly-etal-2025-selfverification,
  title = {On the Self-Verification Limitations of Large Language Models on Reasoning and Planning Tasks},
  author = {Stechly, Kaya and Valmeekam, Karthik and Kambhampati, Subbarao},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year = {2025}, eprint = {2402.08115}, archivePrefix = {arXiv}
}
@inproceedings{qi-etal-2025-mixed,
  title = {Evaluating {LLM}s' Assessment of Mixed-Context Hallucination Through the Lens of Summarization},
  author = {Qi, Siya and Cao, Rui and He, Yulan and Yuan, Zheng},
  booktitle = {Findings of the Association for Computational Linguistics: ACL 2025},
  pages = {16480--16503}, year = {2025}, publisher = {Association for Computational Linguistics},
  doi = {10.18653/v1/2025.findings-acl.847}
}
```

### E.3 Candidates found but not proposed / not verified

- **JEV-as-a-Judge** (Li, Miao, Krishnan, Padman, arXiv:2609.26550) — verified on arXiv; a confidence-based accept/escalate cascade between judges; omitted as less relevant (judge-model cascade, not factuality-type routing). Can be added next to Jung et al. if desired.
- **HalluCounter** (Urlana et al., arXiv:2503.04615) — verified on arXiv; consistency-feature classifier for reference-free detection; omitted (not RAG, no routing).
- **Vectara HHEM**, **TruLens groundedness** — no paper verified; cite as software only if needed.
- **ReDeEP**, **RAGHalu**, **LongTracer**, **HaluGate (vLLM Semantic Router)** — surfaced in searches but not verified on a primary page; not proposed.
- Any claim about chain-of-thought effects in Qi et al. (2025) beyond the abstract — not verified.
