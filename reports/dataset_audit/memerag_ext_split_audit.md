# MEMERAG-EXT Nested Split Audit

- Experiment ID: `EXP0_MEMERAG_0_4`
- Status: **PASS**
- Seed: **42**
- Outer folds: **5**
- Inner folds per outer fold: **5**

## Leakage policy

- All sentence rows belonging to the same `language + query_id` stay together.
- Exact identical context text is treated as a conservative source proxy.
- Exact-context connected components cannot cross outer or inner folds.
- Gold labels are not used to construct fold assignments.

**Limitation:** MEMERAG-EXT exposes no source/document identifier, so true
source-level independence cannot be proven from this schema alone.

## Dataset

- Sentence rows: **1352**
- Queries: **750**
- Context grouping components: **736**
- Max queries in one context group: **3**
- Exact context hashes shared across queries: **16**
- Maximum queries sharing an exact context hash: **2**

## Outer folds

### Outer fold 0

- Train queries: **600**
- Test queries: **150**
- Train sentences: **1078**
- Test sentences: **274**
- Train by language: `{'EN': 120, 'DE': 120, 'ES': 120, 'FR': 120, 'HI': 120}`
- Test by language: `{'EN': 30, 'DE': 30, 'ES': 30, 'FR': 30, 'HI': 30}`

| Inner fold | Development queries | Development sentences |
|---:|---:|---:|
| 0 | 113 | 205 |
| 1 | 127 | 231 |
| 2 | 121 | 224 |
| 3 | 120 | 233 |
| 4 | 119 | 185 |

### Outer fold 1

- Train queries: **600**
- Test queries: **150**
- Train sentences: **1075**
- Test sentences: **277**
- Train by language: `{'EN': 120, 'DE': 120, 'ES': 120, 'FR': 120, 'HI': 120}`
- Test by language: `{'EN': 30, 'DE': 30, 'ES': 30, 'FR': 30, 'HI': 30}`

| Inner fold | Development queries | Development sentences |
|---:|---:|---:|
| 0 | 116 | 221 |
| 1 | 130 | 195 |
| 2 | 117 | 218 |
| 3 | 117 | 223 |
| 4 | 120 | 218 |

### Outer fold 2

- Train queries: **600**
- Test queries: **150**
- Train sentences: **1081**
- Test sentences: **271**
- Train by language: `{'EN': 120, 'DE': 120, 'ES': 120, 'FR': 120, 'HI': 120}`
- Test by language: `{'EN': 30, 'DE': 30, 'ES': 30, 'FR': 30, 'HI': 30}`

| Inner fold | Development queries | Development sentences |
|---:|---:|---:|
| 0 | 115 | 210 |
| 1 | 122 | 224 |
| 2 | 120 | 205 |
| 3 | 115 | 205 |
| 4 | 128 | 237 |

### Outer fold 3

- Train queries: **600**
- Test queries: **150**
- Train sentences: **1091**
- Test sentences: **261**
- Train by language: `{'EN': 120, 'DE': 120, 'ES': 120, 'FR': 120, 'HI': 120}`
- Test by language: `{'EN': 30, 'DE': 30, 'ES': 30, 'FR': 30, 'HI': 30}`

| Inner fold | Development queries | Development sentences |
|---:|---:|---:|
| 0 | 112 | 196 |
| 1 | 125 | 236 |
| 2 | 122 | 223 |
| 3 | 112 | 207 |
| 4 | 129 | 229 |

### Outer fold 4

- Train queries: **600**
- Test queries: **150**
- Train sentences: **1083**
- Test sentences: **269**
- Train by language: `{'EN': 120, 'DE': 120, 'ES': 120, 'FR': 120, 'HI': 120}`
- Test by language: `{'EN': 30, 'DE': 30, 'ES': 30, 'FR': 30, 'HI': 30}`

| Inner fold | Development queries | Development sentences |
|---:|---:|---:|
| 0 | 120 | 216 |
| 1 | 120 | 222 |
| 2 | 120 | 218 |
| 3 | 120 | 212 |
| 4 | 120 | 215 |

## Frozen artifacts

- Query index: `<PROJECT_ROOT>\data\processed\memerag_ext_query_index.parquet`
- Query index SHA-256: `b78b53349ad05096e9769fdc8521ce92459c78a481251d863f2184508f56a9f2`
- Nested assignments: `<PROJECT_ROOT>\splits\memerag_ext_nested_assignments.parquet`
- Nested assignments SHA-256: `a5691dcb56fc793bd6356c27ce766fdbc930456176771f20713e53ae45f39164`
- Manifest: `<PROJECT_ROOT>\splits\memerag_ext_nested_manifest.json`

## Validation

All query partition, nested partition, and exact-context leakage checks passed.
