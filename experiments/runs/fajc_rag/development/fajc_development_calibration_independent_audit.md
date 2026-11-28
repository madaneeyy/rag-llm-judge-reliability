# FAJC-RAG Development/Calibration Independent Audit

- Status: **PASS**
- Derived rows: **5408**
- Derived SHA-256: `a9269f7d7071dd3ee3b3d7e919d29d7ff8df6e18f8db435629ce8c64f9714511`

## Outer-fold leakage checks

| Outer fold | Train queries | Dev queries | Cal queries | Outer-test query overlap | Outer-test group overlap |
|---:|---:|---:|---:|---:|---:|
| 0 | 600 | 450 | 150 | 0 | 0 |
| 1 | 600 | 450 | 150 | 0 | 0 |
| 2 | 600 | 450 | 150 | 0 | 0 |
| 3 | 600 | 450 | 150 | 0 | 0 |
| 4 | 600 | 450 | 150 | 0 | 0 |

## Notes

- The FAJC development artifact contains human labels by design.
- Those labels are for method development/calibration only.
- The corresponding outer-test labels are absent from each outer-fold method-development view.
- Exact-context connected-component groups are kept intact.

