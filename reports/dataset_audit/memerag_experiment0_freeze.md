# MEMERAG-EXT Experiment 0 Freeze Record

- Experiment ID: `EXP0_MEMERAG_0_2`
- Status: **PASS_WITH_DOCUMENTED_ANOMALIES**
- Frozen at (UTC): `2026-09-20T18:11:56+00:00`

## Frozen decision

The released *_majority.jsonl labels are the official benchmark gold labels. No gold label is replaced, normalized, or manually corrected.

## Verification result

- Sentence rows: **1352**
- Structural mismatches: **0**
- Raw label-length errors: **0**
- Supplied fine-grained labels not top-ranked: **4**

## Canonical dataset

- Path: `<PROJECT_ROOT>\data\processed\memerag_ext_canonical.parquet`
- SHA-256: `8ff748cee9d31600c4ac003b014c7e36d85d083c8300650c9a1c9b7ca3853ad1`
- Rows: **1352**

## Documented anomalies

### 1. EN / 2261 / sentence 2

- Field: `fine_grained_factuality`
- Raw labels: `['Logical conclusion', 'Wrong reasoning', 'Logical conclusion', 'Contradiction', 'Adds new information']`
- Raw top label: `Logical conclusion`
- Released majority label: `Wrong reasoning`

### 2. DE / 3140050#0 / sentence 1

- Field: `fine_grained_factuality`
- Raw labels: `['Logical conclusion', 'Adds new information', 'Logical conclusion', 'Nuance shift', 'Contradiction']`
- Raw top label: `Logical conclusion`
- Released majority label: `Adds new information`

### 3. DE / 9617132#0 / sentence 0

- Field: `fine_grained_factuality`
- Raw labels: `['Mis-referencing', 'Direct paraphrase', 'Contradiction', 'Adds new information', 'Directparaphrase']`
- Raw top label: `Direct paraphrase`
- Released majority label: `Mis-referencing`

### 4. FR / 12387616#0 / sentence 5

- Field: `fine_grained_factuality`
- Raw labels: `['Other mistake', 'Other', 'Other', 'Adds new information', 'Wrong reasoning']`
- Raw top label: `Other`
- Released majority label: `Other mistake`

## Input hashes

The following raw and majority files were hash-verified before the canonical dataset was written:

- `de.jsonl` — `ebf085cf2c9a3cdc4a495aba3e4c21a890209fafcda49852166a3045d3cf7118`
- `de_majority.jsonl` — `0ea3d2681a7fe0815be7fc9b05f592a551f3a304da611dbca6db8ac92c1f5bfa`
- `en.jsonl` — `955020631266924c31a81691ca29f0f93e7e678e902b6135a9bc134f898f8f18`
- `en_majority.jsonl` — `4886f5cfbe482640b57a691613d277efaeb05494ca0825be15578fb1959ba1a2`
- `es.jsonl` — `8be1e76d5b8e04a988cef92454a62fd6ddac327f26d07dada1cb1d16b7a01a5d`
- `es_majority.jsonl` — `c207924a8b508cbc5ba99866a1309aed399de95dac173b1a5256ab1429e5ff27`
- `fr.jsonl` — `0a92c5364978c6d86ef9e0e721391213dd41256a2bbe92e03dbb22e342b92281`
- `fr_majority.jsonl` — `11c2bf7db8a24bfcc5aca69fc8324f34d409e58b19156261220fd6c9909e06cf`
- `hi.jsonl` — `c11d31f4c2e249d9818d9e194cadfd85897558a1597a86cc9e6674a76f0895ac`
- `hi_majority.jsonl` — `c4dabe1287e0be2b0db880d32828c01d53616c70572088288daa05000677f686`

## Reproducibility rule

No gold label was corrected during canonicalization. The released majority labels remain the benchmark gold labels exactly as supplied.
