# Gap 3: NLI fine-tuning corpus vs MEMERAG-Ext text-overlap scan (v1.0)

Run date: 2026-11-20 (UTC). Scan script: `nli_overlap_scan.py` (this directory). Machine-readable results: `overlap_results.json`. All flagged pairs: `flagged_pairs.csv`. Sources, hashes and licenses: `dataset_provenance.json`.

## Bottom line

- No substantive surface-text overlap was found between the benchmark (1,352 candidate sentences, 3,730 unique context passages) and the **documented fine-tuning data** of `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` @ `8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c` (MultiNLI train + XNLI dev, all 15 languages). This also holds for the secondary corpora, which are **not documented as training data** (MNLI dev matched/mismatched, XNLI test).
- 12 pairs were flagged. After manual inspection, all 12 are trivial: 6 are **short generic strings** and 6 are a **boilerplate/common phrase**. None is classified as genuine overlap.
- 8 of 9 positive controls were caught by the flag they were designed to trigger, and all 9 were caught by at least one flag. The detectors therefore do fire on known overlap. One known gap is described below.
- **This null result does not show that the checkpoint is free of contamination.** See "Coverage limits".

## Inputs

| Item | Source | SHA-256 | Size | Rows |
|---|---|---|---|---|
| MultiNLI 1.0 | https://cims.nyu.edu/~sbowman/multinli/multinli_1.0.zip (retrieved 2026-11-20 12:56:54 to 13:08:43 UTC) | `049f507b9e36b1fcb756cfd5aeb3b7a0cfcb84bf023793652987f7e7e0957822` | 226,850,426 B | train 392,702; dev_matched 10,000; dev_mismatched 10,000 |
| XNLI 1.0 | https://dl.fbaipublicfiles.com/XNLI/XNLI-1.0.zip (retrieved 13:08:43 to 13:09:22 UTC; MD5 matches the server's S3 metadata) | `4ba1d5e1afdb7161f0f23c66dc787802ccfa8a25a3ddd3b165a35e50df346ab1` | 17,865,352 B | dev 37,350 (2,490 × 15); test 75,150 (5,010 × 15) |
| MEMERAG-Ext | `data/processed/memerag_ext_canonical.parquet` | `8ff748cee9d31600c4ac003b014c7e36d85d083c8300650c9a1c9b7ca3853ad1` | 1,910,988 B | 1,352 sentences, 750 queries |

The corpus row counts match the model card: 392,702 MNLI train pairs and 37,350 XNLI dev pairs. The Hugging Face fallback was not needed.

**Licenses (re-checked before use):**
- MultiNLI: the license is stated in the bundled data-description paper, which the project page and README point to. The corpus is "freely available ... for typical machine learning uses, and may be modified and redistributed". Most of it is under the OANC's permissive terms. The fiction section is under CC BY-SA 3.0 or CC BY 3.0, or is public domain in the US.
- XNLI: CC BY-NC 4.0, from the LICENSE file in the facebookresearch/XNLI GitHub repo.

Both licenses permit this non-commercial research analysis. Only truncated excerpts of the 12 flagged pairs are reproduced here. If the project is ever used commercially, the XNLI NC term needs to be re-checked.

**Benchmark text only.** Only the columns `language, query_id, sentence_id, sentence, context_json` were read, and no gold or label column was loaded. The NLI corpora's labels were also not used: for XNLI they are excluded at read time; for MNLI they are parsed with each JSON line but discarded.

Benchmark units:

| Language | Sentences | Unique passages |
|---|---|---|
| DE | 272 | 746 |
| EN | 226 | 745 |
| ES | 276 | 749 |
| FR | 370 | 749 |
| HI | 208 | 741 |

Passages are deduplicated by (language, raw text). In alphanumeric tokens, sentences have min/median/max length 0/17/92, and passages 2/91/1030.

## Method and parameters

**Normalization**
- `norm`: Unicode NFKC, then `casefold`, then collapse whitespace, then strip.
- `alnum`: the `norm` text with every Unicode category P* (punctuation) or S* (symbol) character replaced by a space, then whitespace collapsed again.
- Devanagari: NFKC only, no transliteration. Combining marks (M*: matras, virama, nukta) are kept. The danda/double danda (U+0964/0965, category Po) is removed in `alnum`.
- Tokens are a whitespace split of `alnum`. This is reasonable for all five benchmark languages, which separate words with spaces. It is not meaningful for the XNLI `zh`/`th` text, but those languages can only match benchmark text through exact or substring checks, and none did.

**Exact match.** Each benchmark unit (sentence or passage) is compared with each corpus text (premise or hypothesis) by raw string equality (`exact_raw`), `norm` equality (`exact_norm`) and `alnum` equality (`exact_alnum`).

**Substring containment.** Containment is checked on `alnum` at token boundaries: `' '+a+' ' in ' '+b+' '`. It runs in both directions:
- benchmark unit inside a corpus text (`bench_in_corpus`)
- corpus text inside a benchmark unit (`corpus_in_bench`)

A hit where the contained text has fewer than 5 tokens is counted but not flagged. Those counts are in `overlap_results.json` under `counts.*.*.meta.short_*`. Exact matches are flagged at any length.

**Near-duplicate detection**
- Word-shingle size n=5 for benchmark sentences and n=8 for passages. Shingles are distinct word n-grams over `alnum` tokens, compared against the same-n shingles of each corpus text.
- Sentences use n=5 because their median length is 17 tokens. With n=8, a 10-token sentence has only 3 shingles, and anything under 8 tokens has none, so paraphrased or lightly edited copies would be missed. Five-grams are the usual choice for sentence-level overlap.
- Passages use n=8 because their median length is 91 tokens. Using 8 sharply reduces collisions on common phrases such as "one of the most important" while still catching any copied premise of 8 or more tokens.
- **Containment** = |shared shingles| / |benchmark-unit shingles|, flagged at ≥ 0.5 (`shingle_bench_containment`).
- **Addition beyond the spec:** corpus-side containment = |shared| / |corpus-text shingles|, also flagged at ≥ 0.5 (`shingle_corpus_containment`). Without it, a short premise copied verbatim into a long passage would score near 0 on benchmark-side containment and go unflagged.
- **Character similarity:** character 5-gram Jaccard on `norm` text, flagged at ≥ 0.8 (`char5_jaccard`).
- **Candidate generation:** an inverted index over benchmark shingles. A pair is a candidate only if it shares at least one shingle, so no all-pairs comparison is needed. Jaccard is computed for every candidate pair and every exact or containment hit.

**Units too short for shingles.** These rely on exact match and containment only:
- 28 sentences have fewer than 5 tokens. Four of them have 0 alphanumeric tokens (`[`, `)`).
- 8 passages have fewer than 8 tokens.
- Most of these short sentences are generation artifacts such as "Answer in French:", "Réponse directe :" and "[End of assistance.]".

**Positive controls.** Synthetic units were built from corpus text and run through the same code path. They are not mixed into the results. Results are listed with the expected flag first:

| Control | Expected flag | Result |
|---|---|---|
| Exact MNLI premise | `exact_raw` | detected |
| Upper-cased, punctuation replaced by spaces | `exact_alnum` | detected |
| Upper-cased, punctuation **deleted** | `exact_alnum` | **not** detected; caught by `shingle_bench_containment` instead |
| One word substituted | shingle / `char5_jaccard` | detected |
| Premise embedded in a real EN passage | `corpus_in_bench` | detected |
| Hypothesis embedded in a longer sentence | `corpus_in_bench` | detected |
| Exact Hindi XNLI-dev premise | `exact_raw` | detected |
| Hindi with danda removed and NFKD | `exact_alnum` | detected |
| German XNLI-dev with a 2-token prefix cut | `bench_in_corpus` | detected |

The miss on the punctuation-deleted control is a known limitation. Because `alnum` replaces punctuation with a space, "Malaysia's" becomes `malaysia s`, while deleting the apostrophe gives `malaysias`. Exact-alnum equality therefore misses copies that delete apostrophes or other internal punctuation. The shingle check still catches them.

## Results

Counts of benchmark units flagged by at least one criterion:

| Corpus | Role | Field | Unique texts | Candidate pairs | Units flagged (any) |
|---|---|---|---|---|---|
| mnli_train | documented training | premise | 128,144 | 69 | sentence EN 1; passage EN 3 |
| mnli_train | documented training | hypothesis | 391,501 | 110 | sentence EN 1; passage EN 1 |
| xnli_dev | documented training | premise | 12,445 | 22 | 0 |
| xnli_dev | documented training | hypothesis | 37,331 | 89 | 0 |
| mnli_dev_matched | not documented as training data | premise | 3,334 | 3 | 0 |
| mnli_dev_matched | not documented as training data | hypothesis | 9,999 | 2 | 0 |
| mnli_dev_mismatched | not documented as training data | premise | 3,335 | 5 | 0 |
| mnli_dev_mismatched | not documented as training data | hypothesis | 9,997 | 4 | 0 |
| xnli_test | not documented as training data | premise | 25,039 | 22 | 0 |
| xnli_test | not documented as training data | hypothesis | 75,101 | 146 | sentence FR 3 |

The 0 counts for the other language × unit cells, and the per-criterion split, are in `overlap_results.json` → `counts`.

**Flag types:**
- Exact equality: 1 pair, `exact_alnum` only, in MNLI train hypotheses.
- `exact_raw` and `exact_norm`: 0 pairs in every corpus.
- Sentence-level `shingle_bench_containment` ≥ 0.5: 0 pairs.
- `char5_jaccard` ≥ 0.8: 0 pairs.

**Unflagged short-string containment** (fewer than 5 tokens, counted only):
- MNLI train premises: 246 distinct short premises occur inside benchmark units, giving 1,349 pairs.
- MNLI train hypotheses: 438 short hypotheses, giving 8,236 pairs.
- XNLI dev: 0.
- In the other direction, 4 to 6 short benchmark units, such as "Answer:", "No, it is not." and "m.", occur inside corpus texts.

### Flagged pairs and manual classification

Every pair below was read in full in `flagged_pairs.csv`.

| # | Corpus / field | Benchmark unit | Flags | Corpus text | Classification |
|---|---|---|---|---|---|
| 1 | mnli_train / hypothesis | passage EN 2635\|ctx4 | corpus_in_bench | "And at the same time!" | short generic string |
| 2 | mnli_train / hypothesis | sentence EN 1859\|0 "No, it is not." | exact_alnum | "No it is not." | short generic string |
| 3 | mnli_train / premise | passage EN 2101\|ctx3 | corpus_in_bench | "And in the United States." | short generic string |
| 4 | mnli_train / premise | passage EN 402\|ctx0 | corpus_in_bench | "how do you do it" | short generic string |
| 5 | mnli_train / premise | passage EN 415\|ctx2 | corpus_in_bench | "According to the U.S." | short generic string |
| 6 | mnli_train / premise | sentence EN 2101\|0 | corpus_in_bench; corpus-side containment 1.0 (1 shared 5-gram) | "And in the United States." | short generic string |
| 7-12 | xnli_test / hypothesis | 3 FR sentences ("Il n'y a pas de ... mentionné dans les passages") × 2 hypotheses | shingle_corpus_containment (0.5 to 0.67; benchmark-side 0.15 to 0.20) | "Il n'y a pas de problème." / "Il n'y a pas de planification informatique." | boilerplate/common phrase (French template "il n'y a pas de") |

| Category | Pairs |
|---|---|
| Genuine overlap | 0 |
| Short generic string | 6 |
| Boilerplate/common phrase | 6 |

## Coverage limits (read before citing)

1. **Only MNLI and XNLI were scanned.** These are the fine-tuning data documented on the model card at the pinned revision. The model card is self-reported, and no undocumented data could be checked.
2. **The pretraining corpus was NOT scanned.** CC100 is CommonCrawl-derived and was used to pretrain mDeBERTa-v3-base. Whether it overlaps the benchmark is **UNRESOLVED**. The benchmark passages are Wikipedia text, and Wikipedia-derived web text is plausibly present in CommonCrawl snapshots, so this cannot be dismissed.
3. **Weights.** The earlier finding that the cached checkpoint's hash matches the revision is evidence about the weights currently in the local cache. It does not prove which bytes were used historically when the project's NLI features were produced, and it does not prove how the checkpoint was trained.
4. **Surface overlap only.** The scan cannot detect:
   - translated overlap (for example, an English MNLI premise and a German benchmark sentence that translates it)
   - paraphrases below the thresholds
   - semantic or template-level leakage
   - copies that delete internal punctuation, at the exact-alnum level only (shingles catch these, see the controls)

   Tokenization is whitespace-based.
5. **Scope of the null result.** A null result shows only that these specific tests, at these thresholds, found no substantive overlap. It does not prove the absence of contamination.

## Component-level risk classification

| Component | Evidence | Classification |
|---|---|---|
| Fine-tuning data as documented (MNLI train + XNLI dev) vs benchmark sentences and passages | 0 genuine-overlap flags; 6 trivial flags; positive controls fire | **Low (surface-level overlap not detected)**. Not "none": translation and paraphrase overlap were not tested. |
| Secondary corpora not documented as training data (MNLI dev m/mm, XNLI test) | 0 genuine; 6 boilerplate flags (XNLI test FR) | **Low (surface-level overlap not detected)** |
| Undocumented fine-tuning data or deviations from the model card | Not testable here; model card is self-reported | **Unresolved** |
| Pretraining corpus (CC100) vs benchmark (especially the Wikipedia passages) | Not scanned | **UNRESOLVED** (plausible exposure of passage text; cannot be quantified) |
| Identity of historically used weights | Cache-hash match only | **Unresolved / evidence only** |
| **Overall checkpoint** | | **Not shown to be contamination-free.** Documented fine-tuning data shows no detectable surface overlap. Pretraining exposure remains unresolved. |

## Reproduction

```
.venv\Scripts\python.exe -I experiments\runs\research_validation_v1_0\gap3_nli_overlap\nli_overlap_scan.py --project-root <PROJECT_ROOT>
```

The script needs `data/raw/nli_provenance_v1_0/{multinli_1.0.zip,XNLI-1.0.zip}` with the hashes above. Those files are git-ignored and must be downloaded again from the URLs above. The script uses only the standard library and pandas, takes about 1 minute, and writes only `overlap_results.json` and `flagged_pairs.csv`. The manual classification of flagged pairs is written into the script (`MANUAL_CLASSIFICATION`). It was assigned after inspecting the first run's flagged pairs, and any new flag would appear as `UNCLASSIFIED`.
