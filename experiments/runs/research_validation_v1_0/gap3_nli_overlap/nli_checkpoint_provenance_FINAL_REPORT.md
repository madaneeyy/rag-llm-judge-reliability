# Gap 3: NLI checkpoint provenance and training-data overlap (final report)

**Date:** 2026-11-20.
**Scope:** the NLI model used to extract the FAJC-RAG router's features.
**Method:**
- read-only review of primary sources;
- a local weight-hash check;
- a text-overlap scan against the documented NLI fine-tuning corpora.

No model inference was run, and no router, threshold or prediction was changed. CC100 was **not** scanned, as instructed.

## The four required distinctions
1. **MNLI/XNLI fine-tuning corpora:** no substantive exact, near-duplicate or containment overlap was detected with MEMERAG-Ext.
2. **CC100 pretraining:** overlap is **unresolved**. The corpus was not scanned.
3. **Historical checkpoint bytes:** **unresolved**. The original feature-extraction run recorded the model revision but **no weight hash**.
4. **Current cache:** the cached `model.safetensors` hash matches the pinned Hugging Face revision. This **does not establish** which weights were used historically.

## Summary of conclusions

| Question | Conclusion |
|---|---|
| Overlap with the **documented NLI fine-tuning data** (MultiNLI train + XNLI dev) | **No substantive overlap detected.** 12 pairs were flagged (6 in MNLI train, 6 in XNLI test, which is not training data) and inspected; all 12 are trivial: 6 short generic strings and 6 common French template phrases. There are no exact, near-duplicate or substantive containment matches. |
| Overlap with the **CC100 pretraining corpus** | **UNRESOLVED.** Not scanned. MEMERAG-Ext context passages are Wikipedia (MIRACL) text, which may well occur in the 2018 CommonCrawl data behind CC100. |
| **Byte identity of the checkpoint used historically** | **UNRESOLVED.** The weights cached locally now match the Hub revision. The historical feature-extraction run recorded the revision but no weight hash. |
| Was MEMERAG-Ext in the checkpoint's training or evaluation data? | **No evidence that it was, and the timeline argues strongly against it.** The current weights were committed in 2022-06 and MEMERAG was published in 2025. This is an inference from dates, not a disclosure by the model authors. |
| **Overall** | **The checkpoint is not shown to be contamination-free.** A null scan result does not prove absence of contamination. |

## 1. Checkpoint identity
| Item | Value | Source / evidence |
|---|---|---|
| Model | `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` | `experiments/runs/fajc_rag/outer_test_nli_features_v1_2/nli_feature_manifest.json` |
| Revision | `8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c` (2024-01-08; added only ONNX exports) | same manifest; [HF API tree](https://huggingface.co/api/models/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli/tree/8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c?expand=true) |
| Weights in that revision | PyTorch weights committed 2022-06-12; `model.safetensors` from the 2023-03-20 conversion | HF API tree (per-file last commit) |
| Label mapping | {0: entailment, 1: neutral, 2: contradiction} | feature manifest |
| Software | transformers 5.18.0; torch 2.14.1+cpu | feature manifest |
| Locally cached `model.safetensors` | SHA-256 `65af59b1ff4450b09ecbf13ca35c840dbf038b26ff8e10e5ea89ca724828ed1e`; matches the Hub LFS hash for the revision | computed 2026-11-20 from `~/.cache/huggingface/hub/models--MoritzLaurer--mDeBERTa-v3-base-mnli-xnli/snapshots/8adb042d…/` |

**Limit:** the hash match is evidence about the weights cached **now**. It does not prove which bytes were loaded during the historical extraction, because no weight hash was recorded at load time.

## 2. Architecture and training data (as documented)
- **Base model:** mDeBERTa-v3-base. 12 layers, hidden size 768, 86M backbone + 190M embedding parameters, 250K SentencePiece vocabulary ([model card](https://huggingface.co/microsoft/mdeberta-v3-base); [DeBERTaV3, arXiv 2111.09543](https://arxiv.org/abs/2111.09543)).
- **Pretraining:** CC100, "the same as XLM-R". This is a CCNet-filtered CommonCrawl corpus covering 100 languages, built from 2018 snapshots ([XLM-R, arXiv 1911.02116](https://arxiv.org/abs/1911.02116); [CC-100](https://data.statmt.org/cc-100/); [CCNet, arXiv 1911.00359](https://arxiv.org/abs/1911.00359)).
- **NLI fine-tuning, as stated on the model card at the pinned revision** ([card](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli/blob/8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c/README.md)):
  - MultiNLI train: 392,702 English pairs;
  - XNLI dev: 2,490 × 15 languages = 37,350 pairs;
  - no machine-translated data;
  - evaluated on XNLI test.
  - The card is self-reported. No training log or data manifest is published, and an earlier 2021 card described the data differently before the weights were replaced in 2022-06.
- **Corpus sources:**
  - MultiNLI premises come from Open American National Corpus genres plus fiction ([Williams et al. 2018](https://arxiv.org/abs/1704.05426)). **Wikipedia is not a source.**
  - XNLI uses the same source genres, professionally translated ([Conneau et al. 2018](https://arxiv.org/abs/1809.05053)).
- **Benchmark, MEMERAG-Ext** ([arXiv 2502.17163](https://arxiv.org/abs/2502.17163), ACL 2025; [GitHub](https://github.com/amazon-science/MEMERAG)):
  - questions from MIRACL, with context from top-5 BM25 Wikipedia passages;
  - answers from 2024-era LLMs;
  - data published 2025-04-29;
  - 1,352 sentences.
- **No contamination disclosure** exists for this checkpoint in any source consulted.

## 3. Overlap scan (MNLI / XNLI vs MEMERAG-Ext)
Full details: `nli_overlap_report.md`, `overlap_results.json`, `flagged_pairs.csv`. Scan code: `nli_overlap_scan.py`.

**Corpora**, downloaded to `data/raw/nli_provenance_v1_0/` (git-ignored):

| Corpus | Source URL | Size (bytes) | SHA-256 | Retrieved (UTC) | Rows | Row counts match model card |
|---|---|---:|---|---|---|---|
| MultiNLI 1.0 | https://cims.nyu.edu/~sbowman/multinli/multinli_1.0.zip | 226,850,426 | `049f507b9e36b1fcb756cfd5aeb3b7a0cfcb84bf023793652987f7e7e0957822` | 2026-11-20 12:56:54 | train 392,702; dev matched 10,000; dev mismatched 10,000 | yes |
| XNLI 1.0 | https://dl.fbaipublicfiles.com/XNLI/XNLI-1.0.zip | 17,865,352 | `4ba1d5e1afdb7161f0f23c66dc787802ccfa8a25a3ddd3b165a35e50df346ab1` | 2026-11-20 13:08:43 | dev 37,350 (2,490 × 15); test 75,150 | yes |

**Licensing (from `dataset_provenance.json`):**
- **MultiNLI.** The data paper bundled in the archive says the corpus "may be modified and redistributed". Most of it is under the OANC licence. The fiction is under CC BY-SA 3.0 or CC BY 3.0, or public domain in the US.
- **XNLI.** CC BY-NC 4.0, from the LICENSE file in the facebookresearch/XNLI GitHub repository (LICENSE SHA-256 `1d8ca660…7a00`). Non-commercial use only, with attribution.

Both permit this non-commercial research analysis. Corpus text is not redistributed beyond the truncated excerpts of flagged pairs shown here. The raw archives sit in git-ignored `data/raw/nli_provenance_v1_0/`.

**Thresholds and parameters (from `overlap_results.json → params`):**

| Parameter | Value |
|---|---|
| Normalisation | NFKC → casefold → collapse whitespace → strip. Alphanumeric variant: Unicode P* and S* characters replaced by a space. Combining marks kept; Devanagari danda removed; no transliteration. |
| Exact match | raw, normalised and alphanumeric string equality |
| Substring containment | token-boundary containment on the alphanumeric variant. Flagged when the contained text has ≥ 5 tokens; shorter hits are counted only. |
| Word-shingle containment | n = 5 for sentences, 8 for passages. Flagged at ≥ 0.5, as benchmark-side containment, or corpus-side as a secondary check. |
| Character near-duplicate | character 5-gram set Jaccard on the normalised text, flagged at ≥ 0.8 |
| Candidate generation | inverted index over benchmark shingles: a pair is a candidate only if it shares at least one shingle |
| Positive controls | 9 synthetic copies. All 9 were detected by some flag. 8 of 9 were detected by the flag designed for that case. The miss is an apostrophe deleted inside a word: the alphanumeric variant splits it, but shingles still catch it. |

**Benchmark side:** the 1,352 sentences and 3,730 unique passages. Text columns only; no label column was read.

**Methods:**
- **Normalisation:** NFKC, casefold and whitespace collapsing, plus an alphanumeric variant. Devanagari gets NFKC only.
- **Exact matching:** raw, normalised and alphanumeric equality.
- **Containment:** word-boundary containment in both directions. Contained strings of 5 words or more are flagged; shorter ones are counted only.
- **Near-duplicates:**
  - word 5-gram shingles for sentences and 8-gram shingles for passages, flagged at containment ≥ 0.5 from either side;
  - character 5-gram Jaccard, flagged at ≥ 0.8.
- **Positive controls:** 9 synthetic copies. All 9 were detected by at least one flag, 8 of them by the flag designed for that case.

**Results:**

| Corpus | Flagged pairs | Classification after inspection |
|---|---:|---|
| MNLI train (documented training data) | 6 | short generic strings (e.g. "According to the U.S.") |
| XNLI dev (documented training data) | 0 | — |
| XNLI test (not training data) | 6 | common French template phrase |
| MNLI dev matched / mismatched | 0 | — |

**All 12 flagged candidate pairs and their disposition** (from `flagged_pairs.csv`; texts truncated):

| # | Corpus (training data?) | Benchmark unit | Flag(s) | Corpus text | Benchmark text (start) | Disposition |
|---:|---|---|---|---|---|---|
| 1 | MNLI train (yes) | passage EN | corpus text inside benchmark | "And at the same time!" | "On 20 June 1970, two days after the Conservative Party's …" | short generic string |
| 2 | MNLI train (yes) | sentence EN | exact (alphanumeric) | "No it is not." | "No, it is not." | short generic string (4 tokens) |
| 3 | MNLI train (yes) | passage EN | corpus text inside benchmark | "And in the United States." | "Soybean is one of the most important commercial crops …" | short generic string |
| 4 | MNLI train (yes) | passage EN | corpus text inside benchmark | "how do you do it" | "The Creme Egg has been marketed in the UK and Ireland …" | short generic string |
| 5 | MNLI train (yes) | passage EN | corpus text inside benchmark | "According to the U.S." | "In 1994, a 1953 "Castle Bravo" program prospectus …" | short generic string |
| 6 | MNLI train (yes) | sentence EN | corpus text inside benchmark; corpus-side shingle containment | "And in the United States." | "Soybeans are grown commercially around the world and in the …" | short generic string |
| 7–12 | XNLI test (no) | sentence FR (3 distinct sentences) | corpus-side shingle containment only | "Il n'y a pas de problème." / "Il n'y a pas de planification informatique." | "Il n'y a pas de fondateur unique …" / "… différence ontologique …" / "… procédure spécifique …" | common phrase (French template "Il n'y a pas de") |

**Results:**
- No pair matched as a raw or normalised string.
- No pair reached benchmark-side shingle containment ≥ 0.5 or character Jaccard ≥ 0.8.
- XNLI dev and both MNLI dev sets: 0 flags.

**Limits of the scan:**
- It detects surface overlap only. Translated or paraphrased overlap is not tested.
- It covers only the corpora the card documents.
- 28 very short sentences and 8 very short passages can be matched only exactly or by containment.

## 4. Contamination-risk classification
| Component | Classification |
|---|---|
| Documented fine-tuning data (MNLI train + XNLI dev) vs MEMERAG-Ext text | **Low:** no substantive surface overlap detected. Not "none". |
| Fine-tuned weights vs MEMERAG-Ext labels or answer sentences | **Low, based on the timeline** (weights 2022; benchmark 2025) |
| Undocumented fine-tuning data (beyond the card's self-report) | **Unresolved** |
| CC100 pretraining vs MEMERAG-Ext **context passages** | **Unresolved (plausible exposure; would be unlabelled pretraining text only)** |
| Byte identity of historically used weights | **Unresolved** |
| Task similarity (NLI labels vs Supported / Contradiction / Adds new information) | Transfer of a related task, not leakage |

## 5. Wording for the paper
> "The router's NLI features come from MoritzLaurer/mDeBERTa-v3-base-mnli-xnli (revision 8adb042), fine-tuned on MultiNLI and the XNLI development set according to its model card. A surface-text overlap scan (exact, normalised, containment and n-gram near-duplicate matching) found no substantive overlap between those corpora and MEMERAG-Ext. Overlap with the model's CC100 pretraining data was not assessed, and MEMERAG-Ext's Wikipedia-derived passages may occur in it. We therefore do not claim the checkpoint is free of benchmark contamination."

## 6. Going forward
Any future NLI extraction should record the SHA-256 of the weight file at load time.
