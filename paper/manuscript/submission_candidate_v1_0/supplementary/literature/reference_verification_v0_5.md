# Reference verification (v0.5) for `manuscript_draft_v0_4.md`

*Prepared 2026-11-21. Input: References section (lines 270–370, 50 entries) and body text (lines 1–269) of `paper/manuscript/manuscript_draft_v0_4.md`. No existing file was edited. Sources were limited to public metadata: doi.org handle API and content negotiation (Crossref BibTeX), api.crossref.org, export.arxiv.org API, ACL Anthology `.bib` pages, and proceedings landing-page meta tags (PMLR, NeurIPS, ICLR), plus web search where no API covered the item. The companion BibTeX file is `paper/manuscript/references_v0_5_candidate.bib` (50 entries).*

**Totals: 48 OK, 2 CORRECTED, 0 UNVERIFIED.** Two OK entries carry caveats (see the notes on Holm and Zhu). Optional page and volume additions are listed separately and are not counted as corrections.

---

## 1. Per-reference status

OK means every printed field (authors, order, initials, year, title, venue, volume/issue, pages, DOI, arXiv ID) matches the primary source.

| # | Reference | Status | Correction / note | Verification URL |
|---|---|---|---|---|
| 1 | Belyi et al. 2025, Luna | OK | COLING 2025 Industry Track, pp. 398–409, matches. No DOI registered (`10.18653/v1/2025.coling-industry.34` returns 404). | https://aclanthology.org/2025.coling-industry.34.bib |
| 2 | Chen et al. 2024, FrugalGPT | OK | TMLR 2024 per MLAnthology. Month: the authors' TMLR PDF header reportedly reads "12/2024". I saw this only in a search summary; the OpenReview API returned a bot challenge. The manuscript gives no month. | https://mlanthology.org/tmlr/2024/chen2024tmlr-frugalgpt/ ; https://arxiv.org/abs/2305.05176 |
| 3 | Conneau et al. 2018, XNLI | OK | DOI resolves to this paper; pp. 2475–2485. | https://doi.org/10.18653/v1/D18-1269 |
| 4 | Cruz Blandón et al. 2025, MEMERAG | OK | | https://doi.org/10.18653/v1/2025.acl-long.1101 |
| 5 | Dhuliawala et al. 2024, CoVe | OK | | https://doi.org/10.18653/v1/2024.findings-acl.212 |
| 6 | Durkalski et al. 2003 | OK | Statistics in Medicine 22(15), 2417–2428. | https://doi.org/10.1002/sim.1438 |
| 7 | Efron 1979 | OK | Annals of Statistics 7(1), 1–26. | https://doi.org/10.1214/aos/1176344552 |
| 8 | Efron 1987 | OK | JASA 82(397), 171–185. | https://doi.org/10.1080/01621459.1987.10478410 |
| 9 | Es et al. 2024, RAGAs | OK | | https://doi.org/10.18653/v1/2024.eacl-demo.16 |
| 10 | Fabbri et al. 2022, QAFactEval | OK | | https://doi.org/10.18653/v1/2022.naacl-main.187 |
| 11 | Field and Welsh 2007 | OK | Crossref gives the journal title as "…Series B: Statistical Methodology"; the short form is acceptable. | https://doi.org/10.1111/j.1467-9868.2007.00593.x |
| 12 | Gu et al. 2024, Survey on LLM-as-a-Judge | **CORRECTED** | The survey is now published as a journal article: *The Innovation* 7(6), 101253 (issue June 2026; Crossref record created 10 Jan 2026), doi:10.1016/j.xinn.2025.101253. The printed "no venue listed" is out of date. The Crossref author list has 18 authors (it adds Zhouchi Lin and Bowen Zhang and reorders the tail); the arXiv v6 list has 16. The first three authors are unchanged. If you cite the journal version, change the in-text year at L37 to 2026. | https://doi.org/10.1016/j.xinn.2025.101253 ; https://api.crossref.org/works/10.1016/j.xinn.2025.101253 ; https://arxiv.org/abs/2411.15594 |
| 13 | He et al. 2023, DeBERTaV3 | OK | arXiv comment: "published as a conference paper at ICLR 2023". | https://arxiv.org/abs/2111.09543 |
| 14 | Holm 1979 | OK (caveat) | Vol. 6(2), 65–70. There is no DOI: `10.2307/4615733` returns 404 from the doi.org handle API, even though aggregators print it. The JSTOR page served a bot challenge, so the stable id 4615733 is confirmed only by secondary indexes. | https://www.jstor.org/stable/4615733 ; https://doi.org/api/handles/10.2307/4615733 (404) |
| 15 | Honovich et al. 2022, TRUE | OK | | https://doi.org/10.18653/v1/2022.naacl-main.287 |
| 16 | Huang et al. 2024 | OK | ICLR 2024 proceedings, pp. 32808–32824 (optional addition). | https://proceedings.iclr.cc/paper_files/paper/2024/hash/8b4add8b0aa8749d80a34ca5d941c355-Abstract-Conference.html |
| 17 | Jacovi et al. 2025, FACTS Grounding | OK | arXiv only; no peer-reviewed venue found. A later, different paper ("The FACTS Leaderboard", arXiv 2512.10791) has a NeurIPS 2026 poster. | https://arxiv.org/abs/2501.03200 |
| 18 | Ji et al. 2024, ANAH | OK | | https://doi.org/10.18653/v1/2024.acl-long.442 |
| 19 | Jung et al. 2025, Trust or Escalate | OK | ICLR 2025, pp. 3101–3125 (optional). | https://proceedings.iclr.cc/paper_files/paper/2025/hash/08dabd5345b37fffcbe335bd578b15a0-Abstract-Conference.html |
| 20 | Kamoi et al. 2024 | OK | TACL 12, 1417–1440. | https://doi.org/10.1162/tacl_a_00713 |
| 21 | Kish 1965 | OK | New York: Wiley. The book has no DOI. Optional: add "(Reissued 1995, Wiley Classics Library, ISBN 978-0-471-10949-5)" (from the v0.4 review). | https://wiley-vch.de/de/fachgebiete/mathematik-und-statistik/survey-sampling-978-0-471-10949-5 |
| 22 | Kovács and Recski 2025, LettuceDetect | OK | arXiv only (v1, "6 pages"); no venue found. | https://arxiv.org/abs/2502.17125 |
| 23 | Kryscinski et al. 2020, FactCC | OK | | https://doi.org/10.18653/v1/2020.emnlp-main.750 |
| 24 | Laban et al. 2022, SummaC | OK | | https://doi.org/10.1162/tacl_a_00453 |
| 25 | Laurer et al. 2024 | OK | Political Analysis 32(1), 84–100. Crossref gives online date June 2023 and the January 2024 issue, so "(online 2023)" is correct. | https://doi.org/10.1017/pan.2023.20 |
| 26 | Liu, H. et al. 2026, Decision Models as Judges | OK | arXiv v1, 27 Oct 2026; 7 authors match. | https://arxiv.org/abs/2610.37229 |
| 27 | Liu, Y. et al. 2023, G-Eval | OK | Anthology renders "Gpt-4"; keep "GPT-4". | https://doi.org/10.18653/v1/2023.emnlp-main.153 |
| 28 | Min et al. 2023, FActScore | OK | | https://doi.org/10.18653/v1/2023.emnlp-main.741 |
| 29 | Mishra et al. 2024, FAVA | OK | Listed on the COLM 2024 accepted-papers page; the arXiv comment also says COLM 2024. | https://colmweb.org/2024/AcceptedPapers.html ; https://arxiv.org/abs/2401.06855 |
| 30 | Niu et al. 2024, RAGTruth | OK | | https://doi.org/10.18653/v1/2024.acl-long.585 |
| 31 | Ong et al. 2025, RouteLLM | OK | The ICLR 2025 title "…from Preference Data" matches the manuscript. pp. 34433–34448 (optional). | https://proceedings.iclr.cc/paper_files/paper/2025/hash/5503a7c69d48a2f86fc00b3dc09de686-Abstract-Conference.html |
| 32 | Panickssery et al. 2024 | OK | NeurIPS 37, pp. 68772–68802 (optional addition). | https://papers.nips.cc/paper_files/paper/2024/hash/7f1f0218e45f5414c79c0679633e47bc-Abstract-Conference.html |
| 33 | Qi et al. 2025 | OK | | https://doi.org/10.18653/v1/2025.findings-acl.847 |
| 34 | Ravi et al. 2024, Lynx | OK | arXiv only (v2); no venue found. | https://arxiv.org/abs/2407.08488 |
| 35 | Saad-Falcon et al. 2024, ARES | OK | | https://doi.org/10.18653/v1/2024.naacl-long.20 |
| 36 | Sadvilkar and Neumann 2020, PySBD | OK | | https://doi.org/10.18653/v1/2020.nlposs-1.15 |
| 37 | Shi et al. 2025, Position bias | **CORRECTED** | The paper is now in the ACL Anthology. Venue: *Proc. IJCNLP-AACL 2025 (Volume 1: Long Papers)*, pp. 292–314, Mumbai, December 2025. doi:10.18653/v1/2025.ijcnlp-long.18, which resolves to this paper. Replace "AACL-IJCNLP 2025 (per arXiv comment)". | https://aclanthology.org/2025.ijcnlp-long.18/ ; https://doi.org/10.18653/v1/2025.ijcnlp-long.18 |
| 38 | Stechly et al. 2025 | OK | ICLR 2025, pp. 98190–98243 (optional). | https://proceedings.iclr.cc/paper_files/paper/2025/hash/f3c5e56274140e0420baa3916c529210-Abstract-Conference.html |
| 39 | Tan et al. 2025, JudgeBench | OK | ICLR 2025, pp. 63277–63303 (optional). The proceedings title capitalises "LLM-Based". | https://proceedings.iclr.cc/paper_files/paper/2025/hash/9e720fce64f91114c49cfd640d821da3-Abstract-Conference.html |
| 40 | Tang et al. 2024, MiniCheck | OK | | https://doi.org/10.18653/v1/2024.emnlp-main.499 |
| 41 | Thakur et al. 2025 | OK | GEM² 2025, pp. 404–430, confirmed by the Anthology bib and the arXiv journal_ref. No DOI registered (`10.18653/v1/2025.gem-1.33` returns 404). | https://aclanthology.org/2025.gem-1.33.bib |
| 42 | Verga et al. 2024, Juries | OK | arXiv only (v2); no venue found. The arXiv metadata spells the name "Hofstatter"; "Hofstätter" is correct. | https://arxiv.org/abs/2404.18796 |
| 43 | Wang, P. et al. 2024a | OK | | https://doi.org/10.18653/v1/2024.acl-long.511 |
| 44 | Wang, R. et al. 2024b, Mixture-of-Prompts | OK | PMLR 235:50043–50064; 6 authors match. | https://proceedings.mlr.press/v235/wang24b.html |
| 45 | Williams et al. 2018, MultiNLI | OK | | https://doi.org/10.18653/v1/N18-1101 |
| 46 | Yu et al. 2026, RT4CHART | OK | arXiv v2, 20 Jul 2026; 5 authors match; no venue. | https://arxiv.org/abs/2603.27752 |
| 47 | Zha et al. 2023, AlignScore | OK | | https://doi.org/10.18653/v1/2023.acl-long.634 |
| 48 | Zhang et al. 2023, MIRACL | OK | TACL 11, 1114–1131. | https://doi.org/10.1162/tacl_a_00595 |
| 49 | Zheng et al. 2023, MT-Bench | OK | NeurIPS 36 Datasets and Benchmarks, pp. 46595–46623 (optional addition). | https://proceedings.neurips.cc/paper_files/paper/2023/hash/91f18a1287b398d378ef22505bf41832-Abstract-Datasets_and_Benchmarks.html |
| 50 | Zhu et al. 2026, Judge Panels | OK (caveat) | The arXiv comment does say "Accepted at WISE 2026", so the manuscript reports it correctly. The paper was not found in the WISE proceedings or in Crossref. | https://arxiv.org/abs/2608.19802 |

## 2. DOI resolution results

All 26 DOIs printed in the manuscript return HTTP 200 from `https://doi.org/api/handles/<doi>`. For each one, the Crossref BibTeX from content negotiation matches the printed title, authors, year and pages:

`10.1002/sim.1438`, `10.1017/pan.2023.20`, `10.1080/01621459.1987.10478410`, `10.1111/j.1467-9868.2007.00593.x`, `10.1162/tacl_a_00453`, `10.1162/tacl_a_00595`, `10.1162/tacl_a_00713`, `10.1214/aos/1176344552`, `10.18653/v1/2020.emnlp-main.750`, `10.18653/v1/2020.nlposs-1.15`, `10.18653/v1/2022.naacl-main.187`, `10.18653/v1/2022.naacl-main.287`, `10.18653/v1/2023.acl-long.634`, `10.18653/v1/2023.emnlp-main.153`, `10.18653/v1/2023.emnlp-main.741`, `10.18653/v1/2024.acl-long.442`, `10.18653/v1/2024.acl-long.511`, `10.18653/v1/2024.acl-long.585`, `10.18653/v1/2024.eacl-demo.16`, `10.18653/v1/2024.emnlp-main.499`, `10.18653/v1/2024.findings-acl.212`, `10.18653/v1/2024.naacl-long.20`, `10.18653/v1/2025.acl-long.1101`, `10.18653/v1/2025.findings-acl.847`, `10.18653/v1/D18-1269`, `10.18653/v1/N18-1101`.

New DOIs proposed here:
- `10.18653/v1/2025.ijcnlp-long.18` (Shi et al.) returns 200 and resolves to the right paper.
- `10.1016/j.xinn.2025.101253` (Gu et al.) returns 200 and resolves to the right paper.

DOIs that must **not** be cited, all of which return 404:
- `10.2307/4615733` (Holm)
- `10.18653/v1/2025.gem-1.33` (Thakur)
- `10.18653/v1/2025.coling-industry.34` (Belyi)

No arXiv ID failed. All 21 printed arXiv IDs returned the expected title and author list from the arXiv API.

## 3. In-text citation consistency

Body checked: lines 1–269. Every author–year citation in the body maps to exactly one reference, and every year matches the reference list. The Liu 2023 / Liu 2026 pair (L21, L37 vs L39) is distinguished by year, and Wang 2024a/2024b (L21, L37 vs L39, L43) by suffix.

**Missing references (cited in the body but not in the list): none.**

**References that are never cited (5):**

| Reference | Where the method is used without a citation | Suggested fix |
|---|---|---|
| Holm (1979) | L13 and L110 ("Holm's adjustment"), L111, L143, L167–168, L263 | L110: "…Holm's adjustment (Holm, 1979) is applied…" |
| Kish (1965) | L219 ("Kish effective n = 314.3") | L219: "(Kish effective n (Kish, 1965) = 314.3 sentences)" |
| Efron (1979) | L113 and L261 (percentile bootstrap) | L113: "paired percentile cluster bootstrap (Efron, 1979; Field and Welsh, 2007)" |
| Field and Welsh (2007) | L113 and L261 (cluster bootstrap) | as above, or at L261 |
| Efron (1987) | L261 ("**BCa** intervals") | L261: "**BCa** intervals (Efron, 1987)" |

Either add these citations or drop the five entries. Most venues require every listed reference to be cited.

**Year mismatches:** none against the current list. If the Gu et al. correction is adopted with the journal version, the in-text year at L37 ("Gu et al. (2024)") must become 2026. Otherwise, keep 2024 and cite the arXiv version with the journal version noted.

**Minor:** In the reference list, the Shi entry's "(per arXiv comment)" and the Gu entry's "(v6, Oct 2025; no venue listed)" are now out of date (see §1).

## 4. Corrected reference list (CORRECTED entries only, manuscript style)

Gu, J., Jiang, X., Shi, Z., et al. (2026). A Survey on LLM-as-a-Judge. *The Innovation*, 7(6), 101253. doi:10.1016/j.xinn.2025.101253. (Preprint: arXiv:2411.15594, 2024.)

*Alternative, if you prefer to keep the 2024 preprint citation:* Gu, J., Jiang, X., Shi, Z., et al. (2024). A Survey on LLM-as-a-Judge. arXiv:2411.15594. Published as *The Innovation*, 7(6), 101253 (2026), doi:10.1016/j.xinn.2025.101253.

Shi, L., Ma, C., Liang, W., Diao, X., Ma, W., and Vosoughi, S. (2025). Judging the Judges: A Systematic Study of Position Bias in LLM-as-a-Judge. In *Proc. IJCNLP-AACL 2025 (Volume 1: Long Papers)*, pp. 292–314. doi:10.18653/v1/2025.ijcnlp-long.18. arXiv:2406.07791.

### Optional additions (not errors)

These page and volume numbers can be added for completeness:
- Huang et al. 2024: *ICLR 2024*, pp. 32808–32824.
- Jung et al. 2025: pp. 3101–3125.
- Ong et al. 2025: pp. 34433–34448.
- Stechly et al. 2025: pp. 98190–98243.
- Tan et al. 2025: pp. 63277–63303.
- Panickssery et al. 2024: *NeurIPS 37*, pp. 68772–68802.
- Zheng et al. 2023: *Advances in Neural Information Processing Systems 36*, pp. 46595–46623.
- Kish 1965: reissue ISBN 978-0-471-10949-5 (1995).

## 5. BibTeX

All 50 entries are in `paper/manuscript/references_v0_5_candidate.bib`, which already includes the two corrections and the optional page numbers. Fields were taken from ACL Anthology `.bib` files for every Anthology paper (addresses and months re-checked against the Anthology), from Crossref BibTeX for journal articles, and from proceedings meta tags for ICLR, NeurIPS and PMLR papers.

Keys follow the ACL Anthology convention:
- one author: `efron-1979-bootstrap`
- two authors: `field-welsh-2007-bootstrapping`, `kovacs-recski-2025-lettucedetect`, `sadvilkar-neumann-2020-pysbd`
- three or more authors: `firstauthor-etal-YEAR-word`

The two Wang 2024 keys are `wang-etal-2024-large-language-models-fair` (2024a) and `wang-etal-2024-one` (2024b). An arXiv-only alternative entry for Gu et al. is included in the file as a comment.
