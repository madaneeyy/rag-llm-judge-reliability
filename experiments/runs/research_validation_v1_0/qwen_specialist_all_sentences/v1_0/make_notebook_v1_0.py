#!/usr/bin/env python
"""Writes kaggle_upload/qwen_specialist_all_sentences_v1_0.ipynb (dual-GPU; protocol v1.0). Run from the repository root.
Execution settings identical to the packaging diagnostic (Ollama 0.34.2, digest 500a1f067a9f, 3 attempts, 2 s backoff,
180 s timeout); only the number of GPU servers differs (two T4s, one queue in frozen order)."""
import json
import sys
from pathlib import Path

D = Path("experiments/runs/research_validation_v1_0")
sys.path.insert(0, str(D))
from kaggle_dual_gpu_notebook_v1_0 import make  # noqa: E402

R = D / "qwen_specialist_all_sentences/v1_0"
cfg = {"protocol": "PROTOCOL_qwen_specialist_all_sentences_v1_0.md", "request_file": "qwen_spec_requests_v1_0.jsonl",
       "request_sha256": json.loads((R / "build_manifest_v1_0.json").read_text())["upload_file_sha256"], "n_rows": 2704,
       "ollama_version": "0.34.2", "digest_prefix": "500a1f067a9f", "timeout_s": 180, "max_attempts": 3, "backoff_fixed_s": 2.0,
       "num_ctx": None, "time_budget_hours": 10.0, "results_file": "qwen_spec_results_v1_0.jsonl", "manifest_file": "qwen_spec_run_manifest_v1_0.json",
       "id_keys": ["exec_position", "language", "query_id", "sentence_id", "outer_fold", "variant", "request_body_sha256"]}
make(cfg, "Qwen3-8B specialists on all sentences (protocol v1.0, dual GPU)", R / "kaggle_upload/qwen_specialist_all_sentences_v1_0.ipynb")
