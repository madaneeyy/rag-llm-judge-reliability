# MEMERAG-EXT Independent Nested-Split Audit

- Status: **PASS**
- Experiment ID: `EXP0_MEMERAG_0_4B`
- Queries: **750**
- Context groups: **736**
- Assignment SHA-256: `a5691dcb56fc793bd6356c27ce766fdbc930456176771f20713e53ae45f39164`
- Query-index SHA-256: `b78b53349ad05096e9769fdc8521ce92459c78a481251d863f2184508f56a9f2`

## Gold leakage check

- Gold-derived columns present in assignments: **None**

## Context-group size distribution

| Group size (queries) | Number of groups |
|---:|---:|
| 1 | 724 |
| 2 | 10 |
| 3 | 2 |

## Outer folds

### Outer fold 0

- Train queries: **600**
- Test queries: **150**
- Train sentences: **1078**
- Test sentences: **274**
- Train by language: `{'DE': 120, 'EN': 120, 'ES': 120, 'FR': 120, 'HI': 120}`
- Test by language: `{'DE': 30, 'EN': 30, 'ES': 30, 'FR': 30, 'HI': 30}`

### Outer fold 1

- Train queries: **600**
- Test queries: **150**
- Train sentences: **1075**
- Test sentences: **277**
- Train by language: `{'DE': 120, 'EN': 120, 'ES': 120, 'FR': 120, 'HI': 120}`
- Test by language: `{'DE': 30, 'EN': 30, 'ES': 30, 'FR': 30, 'HI': 30}`

### Outer fold 2

- Train queries: **600**
- Test queries: **150**
- Train sentences: **1081**
- Test sentences: **271**
- Train by language: `{'DE': 120, 'EN': 120, 'ES': 120, 'FR': 120, 'HI': 120}`
- Test by language: `{'DE': 30, 'EN': 30, 'ES': 30, 'FR': 30, 'HI': 30}`

### Outer fold 3

- Train queries: **600**
- Test queries: **150**
- Train sentences: **1091**
- Test sentences: **261**
- Train by language: `{'DE': 120, 'EN': 120, 'ES': 120, 'FR': 120, 'HI': 120}`
- Test by language: `{'DE': 30, 'EN': 30, 'ES': 30, 'FR': 30, 'HI': 30}`

### Outer fold 4

- Train queries: **600**
- Test queries: **150**
- Train sentences: **1083**
- Test sentences: **269**
- Train by language: `{'DE': 120, 'EN': 120, 'ES': 120, 'FR': 120, 'HI': 120}`
- Test by language: `{'DE': 30, 'EN': 30, 'ES': 30, 'FR': 30, 'HI': 30}`

## Largest context groups

| Group | Queries | Languages | Outer fold |
|---:|---:|---|---:|
| 605 | 3 | HI | 0 |
| 716 | 3 | HI | 1 |
| 56 | 2 | DE | 1 |
| 235 | 2 | EN | 0 |
| 261 | 2 | EN | 3 |
| 206 | 2 | EN | 4 |
| 39 | 2 | DE | 2 |
| 534 | 2 | FR | 3 |
| 642 | 2 | HI | 3 |
| 684 | 2 | HI | 4 |
| 686 | 2 | HI | 2 |
| 709 | 2 | HI | 4 |
| 7 | 1 | DE | 0 |
| 8 | 1 | DE | 2 |
| 9 | 1 | DE | 3 |
| 10 | 1 | DE | 3 |
| 11 | 1 | DE | 2 |
| 12 | 1 | DE | 4 |
| 13 | 1 | DE | 3 |
| 14 | 1 | DE | 2 |

## Methodological limitation

MEMERAG-EXT provides context text but no source/document identifier. Therefore the audit proves query-level and exact-context-text isolation, not latent source-document isolation.
