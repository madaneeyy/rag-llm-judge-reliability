# FAJC-RAG Router Independent Audit

- Status: **PASS**
- Development SHA-256: `a9269f7d7071dd3ee3b3d7e919d29d7ff8df6e18f8db435629ce8c64f9714511`

## Fold summary

| Outer | Development queries | Calibration queries | Embedding threshold | TF-IDF threshold |
|---:|---:|---:|---:|---:|
| 0 | 450 | 150 | 0.42 | 0.44 |
| 1 | 450 | 150 | 0.38 | 0.39 |
| 2 | 450 | 150 | 0.35 | 0.40 |
| 3 | 450 | 150 | 0.47 | 0.95 |
| 4 | 450 | 150 | 0.58 | 0.45 |

## Leakage policy

- Router fitting uses only the corresponding outer-fold development partition.
- Threshold selection uses only the corresponding outer-fold calibration partition.
- No outer-test labels are loaded by the audit.

