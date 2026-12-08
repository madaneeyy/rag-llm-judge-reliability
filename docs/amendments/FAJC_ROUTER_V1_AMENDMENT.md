# FAJC Router v1: documented representation correction

## Why v0 is preserved but not used as evidence of intended router quality

The original embedding router used `SentenceTransformer.max_seq_length = 128` (the library default observed in the environment) and concatenated `QUESTION`, the complete supplied context, and the candidate answer sentence in that order. Tokenization is right-truncated. The read-only diagnostic measured all 5,408 development/calibration rows: every input exceeded 128 tokens and the candidate sentence was fully omitted from every embedding. This is a confirmed implementation defect for candidate-specific routing. The v0 router packages, metrics, manifests, and audit outputs must remain unchanged as a debugging record; the audit `PASS` only established the checks v0 implemented and did not detect candidate omission.

The original vanilla factuality baselines and separately completed ANI/CON verifier development runs are different artifacts; this correction does not overwrite or retroactively alter them.

## Version 0.2 representation amendment

The primary embedding router now uses the same pinned multilingual model revision and 384-dimensional vectors, but changes the input construction:

1. Every rendered input starts with the complete question and candidate answer sentence.
2. Each of the five supplied context passages is tokenized without truncation and divided into overlapping windows on passage-token boundaries. A window normally contains at most 320 passage content tokens with 64-token overlap; if needed, it is shortened until the complete rendered text fits.
3. Each window is verified before embedding to have at most 512 total tokens, including special tokens. The backbone configuration must provide at least 512 positions, and the SentenceTransformer wrapper is explicitly configured to 512.
4. Window embeddings are averaged within each passage and L2-normalized. The five passage representations are then equally averaged and L2-normalized to form one 384-dimensional representation per candidate sentence.
5. The training output saves window metadata and SHA-256 hashes of the exact rendered input text. The independent audit reconstructs the windows from the pinned development artifact and verifies candidate presence, text hashes, token limits, and gap-free coverage of every passage's content-token axis.

The word-TF-IDF ablation is intentionally left as the existing full-string `router_input_text` baseline. It is not subject to Transformer sequence truncation. The primary embedding representation is the component corrected in v0.2.

## Locked protocol elements retained

- The input development/calibration artifact and its SHA-256 remain unchanged.
- The existing five outer-fold views and query/context-grouped 450-query development / 150-query calibration partitions remain unchanged.
- Router targets remain `ANI = Adds new information`, `CON = Contradiction`, `NONE = all other fine-grained categories`.
- Logistic regression configuration, random seed, threshold grid, threshold lexicographic objective, and TF-IDF settings remain unchanged.
- Router fitting uses only the current outer fold's development partition.
- Threshold selection uses only the corresponding calibration partition.
- No outer-test rows/labels or judge API calls are used by training or audit.

This is a substantive, documented representation correction introduced before the integrated held-out evaluation. The new calibration metrics are development-stage diagnostics and must not be described as held-out performance. Do not use v0 calibration metrics as a valid estimate of the intended candidate-aware router.

## Output paths

The new scripts write only to:

`experiments/runs/fajc_rag/routers_v1_candidate_preserving/`

The original `experiments/runs/fajc_rag/routers/` directory is not modified by these scripts.

## Run sequence (PowerShell, from the project root with `.venv` activated)

First, check that help flags only display help:

```powershell
python scripts\30_train_fajc_router_crossfit_v1.py --help
python scripts\31_audit_fajc_router_packages_v1.py --help
```

Then run the preflight. It samples two development and two calibration rows per outer fold, checks/embeds candidate-first context windows, and **does not train a classifier or write project output files**:

```powershell
python scripts\30_train_fajc_router_crossfit_v1.py --preflight-only
```

Inspect the output. Continue only if all ten fold/partition sample checks pass. Then train the new candidate-preserving packages:

```powershell
python scripts\30_train_fajc_router_crossfit_v1.py
```

Finally, run the independent package audit:

```powershell
python scripts\31_audit_fajc_router_packages_v1.py
```

Require `PASS`. The audit checks all five folds' source rows/windows and the frozen router packages. It is not an evaluation of held-out predictive performance, and it does not create an integrated live FAJC inference runner.

The trainer refuses to overwrite a non-empty v1 output directory. If training stops partway through, preserve the logs/artifacts for debugging; only archive or remove that v1 output directory deliberately before a restart. Never delete or overwrite the original v0 output to make room for v1.
