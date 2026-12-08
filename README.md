# When Routing Does Not Help

**A Pre-Specified Evaluation of NLI-Guided Specialist Prompts for LLM Judges of RAG Faithfulness**

Madan Pandey · Independent Researcher

[![Preprint DOI](https://img.shields.io/badge/preprint-10.5281%2Fzenodo.24634163-blue)](https://doi.org/10.5281/zenodo.24634163)
[![Code and data DOI](https://img.shields.io/badge/code%20%26%20data-10.5281%2Fzenodo.24629141-blue)](https://doi.org/10.5281/zenodo.24629141)
[![Code licence: MIT](https://img.shields.io/badge/code-MIT-green)](LICENSE)
[![Data licence: CC BY-NC 4.0](https://img.shields.io/badge/data-CC%20BY--NC%204.0-lightgrey)](LICENSE-DATA)

This repository contains the code, prompts, model requests, model outputs and analysis outputs behind the paper.
Every number, table and figure in the paper can be regenerated offline from the files here; no API access is needed for that.

## Summary

LLM judges are widely used to decide whether each sentence of a retrieval-augmented generation (RAG) answer is
supported by the retrieved passages. In our baseline, all three judges missed unsupported additions more often than
contradictions, so routing each sentence to a prompt written for its likely failure type looks like a natural way to
make them more reliable.

We evaluated one such design, **FAJC-RAG**. Features from a multilingual natural-language-inference (NLI) model drive a
router, fitted separately in each cross-validation fold, that sends each sentence to an *added-information* (ANI)
specialist prompt, a *contradiction* (CON) specialist prompt, or no specialist. A routed sentence takes the specialist's
verdict from the same LLM. The primary endpoint, resampling unit, composition rule and statistical procedure were fixed
in an evaluation plan before any test-set metric was computed.

On **MEMERAG-EXT** (1,352 human-labelled sentences, 750 queries, five languages, five query-grouped folds), FAJC-RAG did
not improve balanced accuracy for any of the three judges:

| Judge | Vanilla BA | FAJC-RAG BA | ΔBA [95% CI] | Holm *p* |
|---|---:|---:|---|---:|
| Qwen3-8B | 0.749 | 0.709 | −0.040 [−0.064, −0.021] | 0.0006 |
| Gemini 3.5 Flash-Lite | 0.806 | 0.805 | −0.001 [−0.016, +0.013] | 0.9095 |
| GPT-OSS-120B | 0.836 | 0.807 | −0.029 [−0.049, −0.011] | 0.0024 |

*BA: balanced accuracy over all 1,352 sentences. Intervals: paired query-cluster bootstrap stratified by fold
(10,000 resamples). p-values: paired query-cluster permutation test, Holm-adjusted across the three judges.*

Post hoc analyses locate the problem in the specialist prompts: they missed more targeted failures than the vanilla
prompt, even on correctly routed sentences and already on development data.

## How FAJC-RAG works

```mermaid
flowchart LR
    S["Answer sentence<br/>+ retrieved passages"] --> V["Vanilla judge prompt"]
    S --> N["Frozen multilingual<br/>NLI model (15 features)"]
    N --> R{"Per-fold router"}
    R -- ANI --> A["ANI specialist prompt"]
    R -- CON --> C["CON specialist prompt"]
    R -- NONE --> K["Keep vanilla verdict"]
    V --> K
    A --> F["Final verdict"]
    C --> F
    K --> F
```

The same LLM answers the vanilla and the specialist prompts, so each judge is compared only with itself.

## Reproducing the paper's numbers (offline)

Tested with Python 3.13 on Windows. Run every command from the repository root.

```bash
pip install -r requirements.txt

# 1. Frozen primary and secondary analysis (as specified in the evaluation contract)
python fajc_outer_test_evaluation_v1_0.py --run

# 2. Post hoc analyses
python paper/manuscript/posthoc_analyses_v1_0/posthoc_analyses_v1_0.py
python experiments/runs/research_validation_v1_0/qwen_prompt_delivery_diagnostic/v1_0/analyse_results_v1_0.py
python experiments/runs/research_validation_v1_0/qwen_specialist_all_sentences/v1_0/analyse_results_v1_0.py

# 3. Tables, figures and prompt listings of the paper
python paper/manuscript/v1_1/scripts/make_tables_v1_1.py
python paper/manuscript/v1_1/scripts/make_dev_table_v1_1.py
python paper/manuscript/v1_1/scripts/make_figures_v1_1.py
python paper/manuscript/v1_1/scripts/make_prompt_files_v1_1.py
```

What to expect:

- All result files are regenerated **byte-identically**. Step 1 also rewrites its run record
  (`evaluation_manifest.json`, `data_integrity_report.json`, the report header) with a new timestamp and git commit, and
  with new hashes for the few input files whose local paths were scrubbed for release (see *Notes*).
- The figure PDFs are regenerated with identical content; their internal PDF identifiers differ.
- On Windows, set `PYTHONIOENCODING=utf-8` before step 1; otherwise printing "Δ" to the console fails.

Re-running model inference is **not** needed to reproduce the paper. If you want to, it requires Ollama for Qwen3-8B,
API keys for Gemini and Groq (copy `.env.example` to `.env`), and the packages in `requirements-inference.txt` for the
NLI features.

## Repository layout

| Path | Contents |
|---|---|
| `fajc_outer_test_evaluation_v1_0.py` | **The frozen evaluator.** Its SHA-256 is recorded in the evaluation manifest, so it stays in the root, unchanged. |
| `paper/manuscript/v1_1/latex/prompts/` | **The exact prompts used** (`vanilla.txt`, `ani.txt`, `con.txt`), extracted from the byte-exact request files and checked against their recorded hashes |
| `src/prompts/` | Vanilla judge prompt and output schema (`baseline_judge.py`); first draft of the specialist prompts (`fajc_verifiers.py`, ANI v0). The final specialist prompts (ANI v2, CON v0) are defined in `scripts/33_run_fajc_verifier_development.py`. |
| `scripts/` | Numbered pipeline from dataset audit to router calibration; see [`scripts/README.md`](scripts/README.md) |
| `scripts/outer_test/` | Test-fold pipeline: preflight checks, NLI features, routing, specialist runs and their independent audits; see [`scripts/outer_test/README.md`](scripts/outer_test/README.md) |
| `docs/amendments/` | Recorded amendments that replaced the original router before any test call |
| `data/processed/` | Canonical MEMERAG-EXT table and query index (derived from the official release) |
| `splits/`, `configs/` | Query-grouped outer folds with development/calibration partitions; configuration |
| `reports/` | Dataset audit (labels checked against the raw annotator votes), vanilla-judge audits, baseline analysis |
| `experiments/runs/baseline/` | Vanilla verdicts of the three judges on all 1,352 sentences, with run manifests |
| `experiments/runs/fajc_rag/` | Development data, routers, NLI features, routes, specialist verdicts (development and test), audits, and the frozen evaluation (`outer_test_evaluation_v1_0/`, including `evaluation_contract.json`) |
| `experiments/runs/research_validation_v1_0/` | Independent re-implementation of the analysis (`gap2_*`), Qwen vanilla audit (`gap1`), NLI training-data overlap scan (`gap3`), and the two post hoc Qwen3-8B re-runs (`qwen_prompt_delivery_diagnostic`, `qwen_specialist_all_sentences`) |
| `paper/manuscript/posthoc_analyses_v1_0/` | Post hoc analyses (specialists on routed subsets; veto and precision-oracle compositions) |
| `paper/manuscript/submission_candidate_v1_0/supplementary/` | `numbers_v1_0.json`: every frozen result, with input hashes |
| `paper/manuscript/v1_1/` | Scripts that generate the paper's tables, figures and prompt listings, and their outputs |
| `RELEASE_MANIFEST.json` | SHA-256 of every file in the repository |

## Notes

- **Provenance first.** Run outputs, manifests and audit reports are kept exactly as produced. Several pipeline steps
  refuse to overwrite their own outputs, so re-running them reports "already exists" by design.
- **Paths.** Absolute local paths in manifests, reports and scripts were replaced by `<PROJECT_ROOT>` or `<HOME>`.
  `RELEASE_MANIFEST.json` lists the affected files with their original SHA-256, so hashes recorded in run manifests
  can still be checked. Model-output `.jsonl` files contain no paths and are byte-identical to the originals.
- **Sampling metadata.** No temperature was sent to Gemini or GPT-OSS-120B (provider defaults applied). Stored
  specialist-run metadata that records `"temperature": 0` for these two judges is therefore inaccurate.
- **Excluded.** A superseded Gemini fold-0 checkpoint and smoke-test runs (excluded from the evaluation by its
  contract); embedding files of the two routers that failed development checks (their packages and metrics are
  included); raw server logs; an incomplete RAGTruth transfer from which no result is reported.
- **Files named `con`.** Some files and folders are named `con` (the contradiction specialist), a reserved name on
  Windows. Git for Windows refuses such paths by default: clone with
  `git -c core.protectNTFS=false clone <url>`, or use Linux, macOS or WSL. The names are kept so that every script
  and manifest matches the original run exactly.

## Changes since v1.0

The [v1.0 release](https://github.com/madaneeyy/rag-llm-judge-reliability/releases/tag/v1.0), archived on Zenodo
(10.5281/zenodo.24629141), keeps the original layout. Since then the repository was tidied without changing any result
or run output:

- The test-fold pipeline scripts moved from the root to `scripts/outer_test/`, and the router amendments to
  `docs/amendments/`. File names are unchanged, so references in the frozen contract and manifests still match.
- Two path lines were updated for the new location (`fajc_heldout_verifier_runner_v1_2.py`,
  `fajc_run_all_con_batches_v1_2.ps1`).
- Removed: a duplicate copy of `fajc_joint_development_audit.py` and of `FAJC_ROUTER_V1_AMENDMENT.md`, and a
  monitoring helper for the unreleased RAGTruth run.
- Added: `matplotlib` to `requirements.txt`, `requirements-inference.txt`, the `--run` flag in the instructions
  above, and pipeline guides in `scripts/`.

## Citation

If you use this material, please cite the paper and the MEMERAG dataset.

```bibtex
@misc{pandey2026routing,
  title     = {When Routing Does Not Help: A Pre-Specified Evaluation of {NLI}-Guided Specialist Prompts for {LLM} Judges of {RAG} Faithfulness},
  author    = {Pandey, Madan},
  year      = {2026},
  publisher = {Zenodo},
  note      = {Preprint},
  doi       = {10.5281/zenodo.24634163}
}

@inproceedings{cruz-blandon-etal-2025-memerag,
  title     = {{MEMERAG}: A Multilingual End-to-End Meta-Evaluation Benchmark for Retrieval Augmented Generation},
  author    = {Cruz Bland{\'o}n, Mar{\'i}a Andrea and Talur, Jayasimha and Charron, Bruno and Liu, Dong and Mansour, Saab and Federico, Marcello},
  booktitle = {Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  year      = {2025},
  pages     = {22577--22595},
  address   = {Vienna, Austria},
  publisher = {Association for Computational Linguistics},
  doi       = {10.18653/v1/2025.acl-long.1101}
}
```

## Licences

- **Code** (`.py`, `.ps1`): MIT, see [`LICENSE`](LICENSE).
- **Data and model outputs** derived from MEMERAG-EXT
  ([Cruz Blandón et al., ACL 2025](https://github.com/amazon-science/MEMERAG)): CC BY-NC 4.0, see
  [`LICENSE-DATA`](LICENSE-DATA). The MEMERAG authors ask that the data not be used to train models; the same request
  applies here. MIRACL passages are under Apache-2.0.
