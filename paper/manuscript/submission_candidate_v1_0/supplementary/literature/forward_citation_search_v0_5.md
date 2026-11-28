# Forward-citation search (v0.5)

**Search date:** 2026-11-21
**Purpose:** Find papers that cite three seed papers and check whether any of them already proposes the FAJC-RAG idea. In FAJC-RAG, an off-the-shelf NLI model produces features for each RAG answer sentence. A learned logistic-regression router uses those features to send the sentence to one of two failure-type-specific verifier prompts (unsupported added information, or contradiction) of the same LLM judge, or to leave it with the vanilla prompt. The specialist verdict then replaces the vanilla verdict.

## 1. Index and exact endpoints

Primary index: **Semantic Scholar Graph API** (public, no key, no personal data sent).

| Seed | Lookup endpoint | Citations endpoint | Citing papers returned |
|---|---|---|---|
| RAGTruth (Niu et al., ACL 2024), arXiv:2401.00396 | `GET https://api.semanticscholar.org/graph/v1/paper/arXiv:2401.00396?fields=title,year,citationCount,paperId` | `GET https://api.semanticscholar.org/graph/v1/paper/arXiv:2401.00396/citations?fields=title,year,venue,externalIds,abstract&limit=1000&offset=0` | **518** (citationCount = 518; all in one page, no `next`) |
| MEMERAG (Cruz Blandón et al., ACL 2025) | DOI lookup `DOI:10.18653/v1/2025.acl-long.1101` returned "not found"; resolved through `arXiv:2502.17163` (S2 paperId d3f5655b…, DBLP conf/acl/BlandonTCLMF25) | `GET https://api.semanticscholar.org/graph/v1/paper/arXiv:2502.17163/citations?fields=title,year,venue,externalIds,abstract&limit=1000&offset=0` | **17** |
| RT4CHART (Yu et al. 2026), arXiv:2603.27752 | `GET https://api.semanticscholar.org/graph/v1/paper/arXiv:2603.27752?fields=...` | `GET https://api.semanticscholar.org/graph/v1/paper/arXiv:2603.27752/citations?fields=title,year,venue,externalIds,abstract&limit=1000&offset=0` | **3** |

Cross-check: OpenAlex (`GET https://api.openalex.org/works?filter=doi:10.48550/arxiv.2401.00396`) reports `cited_by_count = 636` for RAGTruth (W4402671555). That is about 118 more citers than Semantic Scholar. The OpenAlex citer list was **not** screened (see Limitations).

Supplementary: one general web search ("NLI router hallucination type-specific verifier prompt LLM judge RAG contradiction unsupported sentence routing") looked for overlapping work that does not cite the seeds.

## 2. Keyword filter

Screening used only shell `grep -i`. No Python was run.

1. **Primary filter** on title and abstract, using the keywords from the brief: `rout|specialist|verifier|contradict|baseless|NLI|entailment|type-specific|fine-grained|judge|multi-agent|cascade|escalat`. This matched 197 of 518 RAGTruth citers.
2. **Strong subset**: `rout(e|ing|er)|specialist|type-specific|cascade|escalat|baseless`. This matched 32 RAGTruth citers, and every one was screened by title and abstract.
3. **Secondary filter**: `type-aware|hallucination[- ]type|per-type|type-conditioned|label-conditioned|error[- ]type|evident conflict|subtle (conflict|introduction)|mixture of (experts|judges)|dispatch|selective (verification|escalation)|gating|gated`.
4. All 17 MEMERAG citers and all 3 RT4CHART citers were screened by title, without a keyword filter.

The titles of all 197 primary-filter hits were scanned. Papers whose title or abstract suggested routing, cascading, gating, or type-specific detection were opened on their primary page (arXiv abstract page) before they were classified.

## 3. Relevant citing papers

Classification key:
- **DIRECT**: the same idea. Signal-based routing of RAG sentences or claims to failure-type-specific prompts or verifiers of an LLM judge.
- **PARTIAL**: a related part of the idea, such as type-specific detection, routing or cascading among judges or models, or label-conditioned verification.
- **NONE**: not related in the relevant sense.

| # | Citation | Venue / year | Cites | Verified URL | Class | Reason |
|---|---|---|---|---|---|---|
| 1 | Liu, Z., Chen, Q., Zhang, J., Lyu, H. *RAGScope: A Leakage-Controlled, Cost-Aware Evidence-Gating Protocol for RAG Hallucination Triage.* | arXiv:2609.39075, 2026 | RAGTruth | https://arxiv.org/abs/2609.39075 | PARTIAL | A cheap learned gate scores RAG answers on RAGTruth and decides whether to accept them, review them, or escalate them to strong verifiers, with grouped CV and bootstrap intervals. It routes by **risk**, not failure type. It works on whole answers, and it does not choose among LLM-judge prompts. |
| 2 | Do Rosario, A., Atef, K. *Jev-as-a-Judge for RAG Claim Verification: Confidence-Gated Cascading Between a Non-Generative Verifier and a Frontier LLM.* | arXiv:2610.20634, 2026 | RAGTruth | https://arxiv.org/abs/2610.20634 | PARTIAL | A confidence-gated cascade sends RAG claims from a decision model to a frontier LLM. A matched random-escalation control does as well as the gate. That is a negative finding about the routing signal, close in spirit to ours. The routing is binary escalation between **different models**, and no prompts are type-specific. |
| 3 | Liu, H., Xue, Z., Wang, Z., Mu, J., Ma, Z., Feng, S., Li, L. *Decision Models as Judges for Hallucination Detection.* | arXiv:2610.37229, 2026 | RAGTruth | https://arxiv.org/abs/2610.37229 | PARTIAL | Benchmarks judges separately on five hallucination types and finds that performance depends strongly on the type. It also tests a confidence cascade of decision models. Items are not routed by type to type-specific prompts. |
| 4 | Chen, X., Zhu, S., Wang, Z. *Beyond Binary Detection: Type-Aware Hallucination Analysis and Hierarchical Detection in Financial Question Answering.* | arXiv:2611.02258, 2026 | RT4CHART | https://arxiv.org/abs/2611.02258 | PARTIAL | A two-stage hierarchical LLM detector first decides hallucinated or not, then assigns one of nine subtypes. This is type-aware detection, but there is no signal-based router and no type-specific verifier prompt that replaces a vanilla verdict. |
| 5 | Hu, M., Xu, R., Lei, D., Li, Y., Wang, M., Ching, E., Kamal, E., Deng, A. *SLM Meets LLM: Balancing Latency, Interpretability and Consistency in Hallucination Detection.* | arXiv:2408.12748, 2024 (preprint) | RAGTruth | https://arxiv.org/abs/2408.12748 | PARTIAL (weak) | A small-model classifier flags hallucinations, then an LLM explains the flagged content. It is a two-stage cascade, but the LLM explains rather than re-judges, and nothing is type-specific. |
| 6 | Yu, B., Zhang, Y., Lin, L., Briand, L., Muñoz, E. *Retromorphic Testing with Hierarchical Verification for Hallucination Detection in RAG* (RT4CHART). | arXiv:2603.27752, 2026 | RAGTruth (also a seed) | https://arxiv.org/abs/2603.27752 | PARTIAL | Claim-level local-to-global verification with entailed, contradicted, or baseless labels. The abstract describes no learned router and no failure-type-specific verifier prompts. |
| 7 | *Adaptive Claim Level Hallucination Detection and Mitigation for BlackBox LLMs on Amazon Bedrock* (ClaimGuard). | IEEE AIC 2026, doi:10.1109/AIC70896.2026.11717234 | RAGTruth | Semantic Scholar abstract only; primary IEEE page **not opened** | PARTIAL (tentative) | A per-claim risk score from retrieval support, verifier disagreement, and guardrail signals selects the cheapest mitigation action. The routing is to **actions** (regenerate, CoVe, rewrite, abstain), not to type-specific judge prompts. Not verified on the primary page, so we do not recommend citing it. |
| 8 | Mulakkayala, S. K. R., van Stein, N., Plaat, A. *Detecting and Repairing Hallucinations in Retrieval-Augmented Generation.* | arXiv:2608.29307, 2026 | RAGTruth | https://arxiv.org/abs/2608.29307 | NONE | Splits answers into claims, checks them, and compares repair strategies. It does not route by failure type. |
| 9 | Peisakhovsky, Y., Gekhman, Z., Mass, Y., Ein-Dor, L., Reichart, R. *Fine-Grained Detection of Context-Grounded Hallucinations Using LLMs.* | arXiv:2509.22582, 2025 | RAGTruth | https://arxiv.org/abs/2509.22582 | NONE | Studies LLM localization of hallucinations and prompting strategies. There are no type-specific prompts and no routing. |

Screened from the abstract in the Semantic Scholar record and judged **NONE** for routing to type-specific judge prompts (primary pages not opened):

- **HaloGuard** (IEEE 2026): combines multi-judge consensus, uncertainty, and lexical features.
- **RAIM** (arXiv:2609.39229): stacked logistic regression over a panel of cheap judges.
- **SynCheck** (EMNLP 2024): decoding-dynamics monitor that detects baseless and contradictory sentences but does not route them.
- **HalluciNot**: an enterprise taxonomy (context versus common knowledge) with one detector model.
- **Enoki**: multi-level OpenIE verification.
- **MARCH**: multi-agent check with information asymmetry.
- **Evidence-Bound SOC Copilots**: claim classes supported, contradicted, or unresolved, with escalation of missing evidence. This is a security operations domain, not judge-prompt routing.
- **Zero Hallucination, by Construction**.
- **Sentence-Level Context Sensitivity** (arXiv:2607.04223).
- **From Twisted Facts to Rogue Agents**.

The remaining keyword hits are benchmarks, surveys, and internal-state or token-level detectors.

MEMERAG citers (17): all are multilingual RAG evaluation or benchmarking papers, such as CalibJudge, "Is Jev a Good Multilingual Judge?", RAGVUE, and "Challenges and Recommendations for LLM-as-a-Judge in Multilingual Settings". None routes items to failure-type-specific prompts, so all are **NONE** (screened by title, plus abstract where it was ambiguous).

RT4CHART citers (3):
- Chen et al. 2026: row 4 above (PARTIAL).
- "Why Retrieval Doesn't Cure Everything" (IJISRT review): NONE.
- RAG-TESTER (arXiv:2608.00054, end-to-end testing): NONE.

Non-citing, from the supplementary web search:
- **HaluGate / vLLM Semantic Router** (https://vllm.ai/blog/2025-12-14-halugate; arXiv:2603.04444). An NLI step labels flagged spans as contradiction (definite) or neutral (unsupported) for diagnostics and policy. It uses NLI to tell contradiction from unsupported, but it does not route to LLM-judge specialist prompts. PARTIAL at most. Not verified in depth.
- **HALT-RAG** (arXiv:2509.07475). An NLI-ensemble meta-classifier with abstention. NONE as routing.

## 4. Conclusion

**No DIRECT overlap was found.** We screened all 518 RAGTruth citers, 17 MEMERAG citers, and 3 RT4CHART citers indexed by Semantic Scholar as of 2026-11-21. None proposes the FAJC-RAG design: an NLI-feature, learned router that sends RAG answer sentences to failure-type-specific verifier prompts (unsupported versus contradiction) of the same LLM judge, with the specialist verdict replacing the vanilla verdict.

The closest work falls into three groups:
- **Risk-gated or confidence-gated escalation**: RAGScope; Jev-as-a-Judge, which also reports that its gate is no better than random escalation; and SLM Meets LLM.
- **Type-dependent judge performance and type-aware hierarchical detection**: Decision Models as Judges; Beyond Binary Detection.
- **Claim-level verification with entailed, contradicted, or baseless labels**: RT4CHART.

These should be cited as related work for the routing-and-cascade component and the type-specific component. None of them combines the two.

## 5. Limitations

- **Index coverage:** Semantic Scholar lists 518 RAGTruth citers, while OpenAlex lists 636. The roughly 118 OpenAlex-only citers were not screened. Google Scholar, which is likely larger still, was not used. Papers outside arXiv, ACL, and IEEE, and non-English papers, may be under-indexed.
- **Date lag:** citation edges for papers from the last 1–3 months (September–November 2026) may not be indexed yet. Workshop and camera-ready versions often appear late.
- **Filter recall:** the keyword filter runs on abstracts. A paper that describes routing only in its body text, or that has no abstract in S2, could be missed. Papers outside the 197 primary-filter hits were screened only through the secondary filters.
- **Abstract-level verification:** classifications rest on the arXiv abstract pages, not the full texts. In particular, the type-specific prompts in Jev-as-a-Judge and Decision Models as Judges were not checked in the full papers. ClaimGuard was not opened on IEEE.
- The MEMERAG DOI did not resolve in S2, so the arXiv ID was used. It maps to the same ACL 2025 paper (DBLP conf/acl/BlandonTCLMF25).

## 6. Recommended citations (BibTeX)

Fields were checked against the arXiv abstract pages opened on 2026-11-21 (titles, authors, IDs, and years as shown there). Add venue fields if camera-ready versions appear.

```bibtex
@misc{liu2026ragscope,
  title         = {{RAGScope}: A Leakage-Controlled, Cost-Aware Evidence-Gating Protocol for {RAG} Hallucination Triage},
  author        = {Liu, Zeming and Chen, Qibai and Zhang, Jingtao and Lyu, Hang},
  year          = {2026},
  eprint        = {2609.39075},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2609.39075}
}

@misc{dorosario2026jev,
  title         = {Jev-as-a-Judge for {RAG} Claim Verification: Confidence-Gated Cascading Between a Non-Generative Verifier and a Frontier {LLM}},
  author        = {Do Rosario, Alden and Atef, Kirollos},
  year          = {2026},
  eprint        = {2610.20634},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2610.20634}
}

@misc{liu2026decisionjudges,
  title         = {Decision Models as Judges for Hallucination Detection},
  author        = {Liu, Haozheng and Xue, Zhaoqian and Wang, Zhongyin and Mu, Junting and Ma, Zihui and Feng, Shuya and Li, Lingyao},
  year          = {2026},
  eprint        = {2610.37229},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2610.37229}
}

@misc{chen2026beyondbinary,
  title         = {Beyond Binary Detection: Type-Aware Hallucination Analysis and Hierarchical Detection in Financial Question Answering},
  author        = {Chen, Xiongyu and Zhu, Sizhen and Wang, Zhuoer},
  year          = {2026},
  eprint        = {2611.02258},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2611.02258}
}

@misc{hu2024slmmeetsllm,
  title         = {{SLM} Meets {LLM}: Balancing Latency, Interpretability and Consistency in Hallucination Detection},
  author        = {Hu, Mengya and Xu, Rui and Lei, Deren and Li, Yaxi and Wang, Mingyu and Ching, Emily and Kamal, Eslam and Deng, Alex},
  year          = {2024},
  eprint        = {2408.12748},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2408.12748}
}

@misc{yu2026rt4chart,
  title         = {Retromorphic Testing with Hierarchical Verification for Hallucination Detection in {RAG}},
  author        = {Yu, Boxi and Zhang, Yuzhong and Lin, Liting and Briand, Lionel and Mu{\~n}oz, Emir},
  year          = {2026},
  eprint        = {2603.27752},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2603.27752}
}
```
