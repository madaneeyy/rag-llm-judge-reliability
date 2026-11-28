#!/usr/bin/env python
"""Verify and analyse the Kaggle results of the Qwen packaging diagnostic (protocol v1.0).

Stage 1 (no labels): completeness, request-hash integrity, model/version, replication vs original verdicts, A-vs-B packaging effect.
Stage 2 (labels; runs only if every Stage-1 integrity check passes): matched-packaging ΔBA with 95% paired query-cluster bootstrap
(stratified by fold, B = 10,000, seed 42). Diagnostic only: no tests, no Holm family. Writes analysis_v1_0.json + .md here.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()
D = ROOT / "experiments/runs/research_validation_v1_0/qwen_prompt_delivery_diagnostic/v1_0"
REQ = D / "kaggle_upload/qwen_diag_requests_v1_0.jsonl"
RES = D / "kaggle_results/qwen_diag_results_v1_0.jsonl"
MAN = D / "kaggle_results/qwen_diag_run_manifest_v1_0.json"
IDT = ROOT / "experiments/runs/fajc_rag/outer_test_evaluation_v1_0/evaluation_identity_table.parquet"
IDT_SHA = "6792b35e2d90c3b95abe71e2b3a1627b2da9f615a3342ae1628148427b8fd282"
REQ_SHA = "8f7c459c45a054c0bdf378183ce7090eca39993417fb1cb3bcc9016b4d9a9aaa"
S, NS = "Supported", "Not Supported"
sha = lambda b: hashlib.sha256(b).hexdigest()
checks = {}

# ---------------- Stage 1: integrity (no labels)
checks["request_file_hash"] = sha(REQ.read_bytes()) == REQ_SHA
reqs = {r["exec_position"]: r for r in map(json.loads, REQ.read_text(encoding="utf-8").splitlines())}
res = [json.loads(l) for l in RES.read_text(encoding="utf-8").splitlines() if l.strip()]
man = json.loads(MAN.read_text(encoding="utf-8"))
succ = [r for r in res if r["status"] == "success"]
pos = [r["exec_position"] for r in succ]
checks["one_success_per_request"] = sorted(pos) == sorted(reqs) and len(pos) == len(set(pos)) == 2704
checks["request_hash_matches_upload"] = all(r["request_body_sha256"] == reqs[r["exec_position"]]["request_body_sha256"] for r in succ)
checks["identity_matches_upload"] = all(all(r[k] == reqs[r["exec_position"]][k] for k in ("language", "query_id", "sentence_id", "outer_fold", "variant")) for r in succ)
checks["valid_verdicts"] = all(r["verdict"] in (S, NS) for r in succ)
checks["ollama_0_34_2"] = man.get("ollama_version") == "0.34.2"
checks["model_digest_500a1f067a9f"] = str(man.get("model_digest", "")).startswith("500a1f067a9f")
checks["manifest_results_hash"] = man.get("results_sha256") == sha(RES.read_bytes())
failures = [r for r in res if r["status"] == "failure"]
print("integrity:", json.dumps(checks, indent=1), "| failure records:", len(failures))
if not all(checks.values()):
    sys.exit("INTEGRITY FAILURE: labels not loaded; report the failed checks")

key = lambda r: (r["language"], str(r["query_id"]), int(r["sentence_id"]))
V = pd.DataFrame([{"language": r["language"], "query_id": str(r["query_id"]), "sentence_id": int(r["sentence_id"]), "variant": r["variant"],
                   "verdict": r["verdict"], "attempts": r["attempt"]} for r in succ])
W = V.pivot_table(index=["language", "query_id", "sentence_id"], columns="variant", values="verdict", aggfunc="first").reset_index()
assert len(W) == 1352

# original vanilla verdicts and frozen specialists/routes (identity table; label columns NOT read in stage 1)
assert sha(IDT.read_bytes()) == IDT_SHA
T = pd.read_parquet(IDT, columns=["judge_id", "outer_fold", "language", "query_id", "sentence_id", "query_key", "routing_decision",
                                  "vanilla_verdict", "specialist_verdict", "fajc_verdict"])
T = T[T.judge_id == "local_qwen3_8b"].copy()
T["query_id"] = T.query_id.astype(str); T["sentence_id"] = T.sentence_id.astype(int)
M = T.merge(W, on=["language", "query_id", "sentence_id"], how="inner", validate="one_to_one")
assert len(M) == 1352
stage1 = {
    "replication_A_vs_original_agreement": float((M.A == M.vanilla_verdict).mean()),
    "replication_discordant": int((M.A != M.vanilla_verdict).sum()),
    "packaging_A_vs_B_agreement": float((M.A == M.B).mean()),
    "packaging_flips_A_S_to_B_NS": int(((M.A == S) & (M.B == NS)).sum()),
    "packaging_flips_A_NS_to_B_S": int(((M.A == NS) & (M.B == S)).sum()),
    "failure_records": len(failures), "retried_successes": int((V.attempts > 1).sum()),
}
print("stage 1:", json.dumps(stage1, indent=1))

# ---------------- Stage 2: labels (integrity passed)
G = pd.read_parquet(IDT, columns=["judge_id", "language", "query_id", "sentence_id", "gold_factuality"])
G = G[G.judge_id == "local_qwen3_8b"].drop(columns="judge_id"); G["query_id"] = G.query_id.astype(str); G["sentence_id"] = G.sentence_id.astype(int)
M = M.merge(G, on=["language", "query_id", "sentence_id"], validate="one_to_one")
routed = M.routing_decision.isin(["ANI", "CON"])
M["fajc_A"] = np.where(routed, M.specialist_verdict, M.A)
M["fajc_B"] = np.where(routed, M.specialist_verdict, M.B)


def counts(col):
    g = M.gold_factuality; c = M[col].eq(g)
    x = pd.DataFrame({"f": M.outer_fold, "q": M.query_key, "nS": g.eq(S), "nNS": g.eq(NS), "cS": c & g.eq(S), "cNS": c & g.eq(NS)})
    return x.groupby(["f", "q"])[["nS", "nNS", "cS", "cNS"]].sum()


ba = lambda m: 0.5 * (m[..., 2] / m[..., 0] + m[..., 3] / m[..., 1])
idx = counts("A").index
folds = idx.get_level_values(0).to_numpy()
rng = np.random.default_rng(42)
Wt = np.zeros((10_000, len(idx)))
for f in np.unique(folds):
    ii = np.flatnonzero(folds == f)
    dr = rng.integers(0, len(ii), size=(10_000, len(ii)))
    for b in range(10_000):
        Wt[b, ii] += np.bincount(dr[b], minlength=len(ii))


def dba(a, b):
    A, B = counts(a).to_numpy(float), counts(b).to_numpy(float)
    d = ba(Wt @ B) - ba(Wt @ A)
    return {"ba_" + a: float(ba(A.sum(0))), "ba_" + b: float(ba(B.sum(0))), "delta": float(ba(B.sum(0)) - ba(A.sum(0))),
            "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}


stage2 = {"frozen_reference_vanilla_vs_fajc": dba("vanilla_verdict", "fajc_verdict"),
          "matched_packaging_B_vs_fajcB": dba("B", "fajc_B"),
          "same_run_original_packaging_A_vs_fajcA": dba("A", "fajc_A"),
          "packaging_effect_on_vanilla_A_vs_B": dba("A", "B"),
          "rerun_noise_original_vs_A": dba("vanilla_verdict", "A")}
print("stage 2:", json.dumps(stage2, indent=1))
out = {"role": "DIAGNOSTIC (protocol v1.0): descriptive bootstrap intervals; no tests; frozen results unchanged",
       "integrity_checks": checks, "stage1_no_labels": stage1, "stage2_labels": stage2,
       "inputs_sha256": {"requests": REQ_SHA, "results": sha(RES.read_bytes()), "manifest": sha(MAN.read_bytes()), "identity_table": IDT_SHA}}
(D / "analysis_v1_0.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print("written", D / "analysis_v1_0.json")
