# RAG LLM-Judge Reliability

A reproducible research project auditing the reliability of LLM-as-judge systems for Retrieval-Augmented Generation (RAG) evaluation.

## Research question

This study investigates whether LLM judges agree with human judgments of RAG answer factual support, how judge errors vary across failure categories and model/access configurations, and whether failure-aware correction can improve reliability without introducing excessive false rejections.

## Primary benchmark

The primary benchmark is MEMERAG-EXT:

- 750 unique queries
- 1,352 answer-sentence instances
- 5 languages: English, German, Spanish, French, Hindi
- Human majority target: Supported / Not Supported
- Fine-grained factuality failure categories

The experiment uses grouped nested cross-validation at the query level to prevent related observations from crossing evaluation boundaries.

## Baseline judges

The baseline study evaluates representative judge configurations:

- Local open-weight: Qwen3-8B
- Hosted open-weight: GPT-OSS-120B via Groq
- Closed low-cost: Gemini Flash-Lite

Exact model/provider settings are frozen in the experiment configuration and run metadata.

## Current status

- Dataset audit and freeze: complete
- Nested split construction and independent audit: complete
- Qwen3-8B five-fold baseline: complete and independently audited
- Groq baseline: pending provider quota
- Gemini baseline: pending completion
- Baseline reliability analysis: pending completion of the judge matrix
- FAJC/APE comparison: pending baseline analysis

## Reproducibility

The project preserves:

- frozen dataset and split hashes;
- exact prompt versions;
- model/provider identity;
- inference configuration;
- request provenance;
- raw model responses in external experiment archives;
- run manifests and environment metadata;
- independent artifact audits;
- experiment ledger entries.

Large inference outputs, raw benchmark files, credentials, virtual environments, and temporary runtime artifacts are intentionally kept outside the main Git repository.

## Repository structure

```text
configs/         Frozen experiment configuration
data/processed/  Local processed research data
experiments/     Experiment metadata and ledger
reports/         Dataset and experiment audit reports
scripts/         Reproducible experiment scripts
splits/          Frozen evaluation assignments
src/             Core prompts and experiment components