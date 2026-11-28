# When Routing Does Not Help: A Pre-Specified Evaluation of NLI-Guided Specialist Prompts for LLM Judges of RAG Faithfulness

Code and data for the paper by Madan Pandey (Independent Researcher).

This package contains the code, prompts, model requests, model outputs and analysis outputs behind the paper
*When Routing Does Not Help: A Pre-Specified Evaluation of NLI-Guided Specialist Prompts for LLM Judges of RAG Faithfulness*. Every number, table and figure in the paper can be regenerated offline from the files here; no API
access is needed for that.

## What the study does
Three LLM judges (Qwen3-8B, Gemini 3.5 Flash-Lite, GPT-OSS-120B) decide whether each sentence of a RAG answer is
supported by the retrieved passages, on MEMERAG-EXT (1,352 human-labelled sentences, 750 queries, five languages,
five query-grouped folds). FAJC-RAG routes each sentence, using features from a multilingual NLI model, to an
added-information (ANI) or contradiction (CON) specialist prompt of the same judge, or keeps the vanilla verdict.
The primary endpoint (paired change in balanced accuracy, Holm across judges) was fixed before scoring.

## Layout
| Path | Contents |
|---|---|
| `src/prompts/` | Vanilla (`baseline_judge.py`) and specialist (`fajc_verifiers.py`) prompts and output schemas |
| `scripts/` | Numbered pipeline: dataset audit and freeze (01-07), vanilla judging and audits (08-27), FAJC-RAG development, router, NLI features and calibration (28-36) |
| `fajc_*.py`, `*.ps1` (root) | Outer-test pipeline: NLI extraction, routing, specialist runs, independent audits, evaluation (`fajc_outer_test_evaluation_v1_0.py`) |
| `FAJC_ROUTER_*.md` | Recorded amendments replacing the original router before any test call |
| `data/processed/` | Canonical MEMERAG-EXT table and query index (derived from the official release) |
| `splits/`, `configs/` | Query-grouped outer folds and inner development/calibration partitions; configuration |
| `reports/` | Dataset audit (label verification against raw votes), vanilla-judge audits and baseline analysis |
| `experiments/runs/baseline/` | Vanilla verdicts of the three judges, all 1,352 sentences, with run manifests |
| `experiments/runs/fajc_rag/` | Development partitions, router development and calibration, NLI features, routes, specialist verdicts (development and test), audits and the frozen evaluation (`outer_test_evaluation_v1_0/`, including `evaluation_contract.json`) |
| `experiments/runs/research_validation_v1_0/` | Independent re-implementation of the analysis (gap2_*), Qwen vanilla audit (gap1), NLI training-data overlap scan (gap3), and the two post hoc Qwen3-8B re-runs: prompt packaging (`qwen_prompt_delivery_diagnostic`) and specialists on all sentences (`qwen_specialist_all_sentences`), each with protocol, byte-exact request file, Kaggle notebook, results and analysis |
| `paper/manuscript/posthoc_analyses_v1_0/` | Post hoc analyses (specialists on routed subsets, veto and precision-oracle compositions) |
| `paper/manuscript/submission_candidate_v1_0/supplementary/` | `numbers_v1_0.json` (all frozen results, with input hashes) |
| `paper/manuscript/v1_1/scripts/` | Scripts that generate every table, figure and prompt listing in the paper |
| `RELEASE_MANIFEST.json` | SHA-256 of every file in this package |

## Reproducing the paper's numbers (offline)
```
pip install -r requirements.txt
python fajc_outer_test_evaluation_v1_0.py                  # frozen primary and secondary analysis (see the evaluation contract)
python paper/manuscript/posthoc_analyses_v1_0/posthoc_analyses_v1_0.py
python experiments/runs/research_validation_v1_0/qwen_prompt_delivery_diagnostic/v1_0/analyse_results_v1_0.py
python experiments/runs/research_validation_v1_0/qwen_specialist_all_sentences/v1_0/analyse_results_v1_0.py
python paper/manuscript/v1_1/scripts/make_tables_v1_1.py
python paper/manuscript/v1_1/scripts/make_dev_table_v1_1.py
python paper/manuscript/v1_1/scripts/make_figures_v1_1.py
python paper/manuscript/v1_1/scripts/make_prompt_files_v1_1.py
```
Run all commands from the package root. Re-running model inference requires an Ollama installation (Qwen3-8B)
and API keys for Gemini and Groq; copy `.env.example` to `.env` and fill in your own keys.

## Notes
- **Paths.** Absolute local paths in manifests, reports and scripts were replaced by `<PROJECT_ROOT>` or `<HOME>`.
  `RELEASE_MANIFEST.json` lists the affected files with their original SHA-256, so hashes recorded in run manifests
  can still be checked. Model-output `.jsonl` files contain no paths and are byte-identical to the originals.
- **Sampling metadata.** No temperature was sent to Gemini or GPT-OSS-120B (provider defaults applied). Stored
  specialist-run metadata that records `"temperature": 0` for these two judges is therefore inaccurate.
- **Excluded.** A superseded Gemini fold-0 checkpoint and smoke-test runs (excluded from the evaluation by its
  contract); embedding files of the two routers that failed development checks (their packages and metrics are
  included); raw server logs; an incomplete RAGTruth transfer from which no result is reported.
- **Data licence.** MEMERAG-EXT (Cruz Blandón et al., ACL 2025; https://github.com/amazon-science/MEMERAG) is
  released under CC BY-NC 4.0, and its authors ask that it not be used to train models. All files derived from it,
  including the model outputs, are shared under CC BY-NC 4.0 with the same request (see `LICENSE-DATA`). MIRACL
  passages are under Apache-2.0.
- **Code licence.** MIT (see `LICENSE`).
- **Windows users.** A few files and folders are named `con` (the contradiction specialist), which is a reserved
  device name on Windows. Use Linux, macOS or WSL to clone the repository; to unpack the archive on Windows, use
  7-Zip rather than Explorer. The names are kept unchanged so that every script and manifest matches the original
  run exactly.
