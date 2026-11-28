#!/usr/bin/env python
"""Verify and analyse the Kaggle results of the Qwen 'specialists on all sentences' diagnostic (protocol v1.0).
Stage 1 (no labels): integrity + host replication. Stage 2 (labels; only if Stage 1 integrity passes): D1-D4 and category rates.
Run from the repository root. Writes analysis_v1_0.json here."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()
RV = ROOT / "experiments/runs/research_validation_v1_0"
D = RV / "qwen_specialist_all_sentences/v1_0"
REQ = D / "kaggle_upload/qwen_spec_requests_v1_0.jsonl"
RES = D / "kaggle_results/qwen_spec_results_v1_0.jsonl"
MAN = D / "kaggle_results/qwen_spec_run_manifest_v1_0.json"
REQ_SHA = "4153f9d16f2caefef7ef9f0339941b7a7c1e856903f746aa64d9dd7c16b28958"
VB = RV / "qwen_prompt_delivery_diagnostic/v1_0/kaggle_results/qwen_diag_results_v1_0.jsonl"
VB_ANALYSIS = RV / "qwen_prompt_delivery_diagnostic/v1_0/analysis_v1_0.json"
IDT = ROOT / "experiments/runs/fajc_rag/outer_test_evaluation_v1_0/evaluation_identity_table.parquet"
IDT_SHA = "6792b35e2d90c3b95abe71e2b3a1627b2da9f615a3342ae1628148427b8fd282"
S, NS = "Supported", "Not Supported"
sha = lambda b: hashlib.sha256(b).hexdigest()
K = ["language", "query_id", "sentence_id"]

# ---------------- Stage 1
checks = {"request_file_hash": sha(REQ.read_bytes()) == REQ_SHA}
reqs = {r["exec_position"]: r for r in map(json.loads, REQ.read_text(encoding="utf-8").splitlines())}
res = [json.loads(l) for l in RES.read_text(encoding="utf-8").splitlines() if l.strip()]
man = json.loads(MAN.read_text(encoding="utf-8"))
succ = [r for r in res if r["status"] == "success"]
pos = [r["exec_position"] for r in succ]
checks["one_success_per_request"] = sorted(pos) == sorted(reqs) and len(pos) == len(set(pos)) == 2704
checks["request_hash_matches_upload"] = all(r["request_body_sha256"] == reqs[r["exec_position"]]["request_body_sha256"] for r in succ)
checks["identity_matches_upload"] = all(all(r[k] == reqs[r["exec_position"]][k] for k in K + ["outer_fold", "variant"]) for r in succ)
checks["valid_verdicts"] = all(r["verdict"] in (S, NS) for r in succ)
checks["ollama_0_34_2"] = man.get("ollama_version") == "0.34.2"
checks["model_digest_500a1f067a9f"] = str(man.get("model_digest", "")).startswith("500a1f067a9f")
checks["manifest_results_hash"] = man.get("results_sha256") == sha(RES.read_bytes())
vb_hash = json.loads(VB_ANALYSIS.read_text(encoding="utf-8"))["inputs_sha256"]["results"]
checks["vanilla_B_results_unchanged"] = sha(VB.read_bytes()) == vb_hash
failures = [r for r in res if r["status"] == "failure"]
print("integrity:", json.dumps(checks, indent=1), "| failure records:", len(failures))
if not all(checks.values()):
    sys.exit("INTEGRITY FAILURE: labels not loaded; report the failed checks")

V = pd.DataFrame([{"language": r["language"], "query_id": str(r["query_id"]), "sentence_id": int(r["sentence_id"]),
                   "variant": r["variant"], "verdict": r["verdict"], "attempts": r["attempt"]} for r in succ])
W = V.pivot_table(index=K, columns="variant", values="verdict", aggfunc="first").reset_index().rename(columns={"ANI": "ani_all", "CON": "con_all"})
B = pd.DataFrame([{"language": r["language"], "query_id": str(r["query_id"]), "sentence_id": int(r["sentence_id"]), "B": r["verdict"]}
                  for r in map(json.loads, VB.read_text(encoding="utf-8").splitlines()) if r.get("status") == "success" and r["variant"] == "B"])
assert len(W) == 1352 and len(B) == 1352
assert sha(IDT.read_bytes()) == IDT_SHA
T = pd.read_parquet(IDT, columns=["judge_id", "outer_fold", "language", "query_id", "sentence_id", "query_key", "routing_decision", "specialist_verdict"])
T = T[T.judge_id == "local_qwen3_8b"].drop(columns="judge_id")
T["query_id"] = T.query_id.astype(str); T["sentence_id"] = T.sentence_id.astype(int)
M = T.merge(W, on=K, validate="one_to_one").merge(B, on=K, validate="one_to_one")
assert len(M) == 1352
routed = M.routing_decision.isin(["ANI", "CON"])
M["rerun_routed"] = np.where(M.routing_decision == "ANI", M.ani_all, np.where(M.routing_decision == "CON", M.con_all, None))
r_ = M[routed]
stage1 = {"host_replication_routed_agreement": float((r_.rerun_routed == r_.specialist_verdict).mean()),
          "host_replication_discordant": int((r_.rerun_routed != r_.specialist_verdict).sum()), "routed_n": int(routed.sum()),
          "ani_all_vs_B_agreement": float((M.ani_all == M.B).mean()), "con_all_vs_B_agreement": float((M.con_all == M.B).mean()),
          "failure_records": len(failures), "retried_successes": int((V.attempts > 1).sum())}
print("stage 1:", json.dumps(stage1, indent=1))

# ---------------- Stage 2 (labels)
G = pd.read_parquet(IDT, columns=["judge_id", "language", "query_id", "sentence_id", "gold_factuality", "gold_fine_grained_factuality"])
G = G[G.judge_id == "local_qwen3_8b"].drop(columns="judge_id"); G["query_id"] = G.query_id.astype(str); G["sentence_id"] = G.sentence_id.astype(int)
M = M.merge(G, on=K, validate="one_to_one")
cat = M.gold_fine_grained_factuality.astype(str)
is_ani, is_con = cat.eq("Adds new information"), cat.eq("Contradiction")
assert int(is_ani.sum()) == 233 and int(is_con.sum()) == 86, (int(is_ani.sum()), int(is_con.sum()))
M["fajc_single_host"] = np.where(routed, M.rerun_routed, M.B)
M["oracle"] = np.where(is_ani, M.ani_all, np.where(is_con, M.con_all, M.B))

qidx = M.groupby(["outer_fold", "query_key"]).size().index
folds = qidx.get_level_values(0).to_numpy()
rng = np.random.default_rng(42)
Wt = np.zeros((10_000, len(qidx)))
for f in np.unique(folds):
    ii = np.flatnonzero(folds == f)
    dr = rng.integers(0, len(ii), size=(10_000, len(ii)))
    for b in range(10_000):
        Wt[b, ii] += np.bincount(dr[b], minlength=len(ii))


def counts(col):
    g = M.gold_factuality; c = M[col].eq(g)
    x = pd.DataFrame({"f": M.outer_fold, "q": M.query_key, "nS": g.eq(S), "nNS": g.eq(NS), "cS": c & g.eq(S), "cNS": c & g.eq(NS)})
    out = x.groupby(["f", "q"])[["nS", "nNS", "cS", "cNS"]].sum().reindex(qidx)
    return out.to_numpy(float)


ba = lambda m: 0.5 * (m[..., 2] / m[..., 0] + m[..., 3] / m[..., 1])


def dba(a, b):
    A, Bc = counts(a), counts(b)
    d = ba(Wt @ Bc) - ba(Wt @ A)
    return {"ba_" + a: float(ba(A.sum(0))), "ba_" + b: float(ba(Bc.sum(0))), "delta": float(ba(Bc.sum(0)) - ba(A.sum(0))),
            "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}


def rate(col, mask):
    x = pd.DataFrame({"f": M.outer_fold, "q": M.query_key, "n": mask, "s": mask & M[col].eq(S)})
    return x.groupby(["f", "q"])[["n", "s"]].sum().reindex(qidx).to_numpy(float)


def drate(a, b, mask):
    A, Bc = rate(a, mask), rate(b, mask)
    bw = lambda m: m[..., 1] / m[..., 0]
    d = bw(Wt @ Bc) - bw(Wt @ A)
    return {"n": int(mask.sum()), "p_" + a: float(bw(A.sum(0))), "p_" + b: float(bw(Bc.sum(0))), "delta": float(bw(Bc.sum(0)) - bw(A.sum(0))),
            "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}


stage2 = {"D1_ani_all_vs_B": dba("B", "ani_all"), "D2_con_all_vs_B": dba("B", "con_all"),
          "D3_fajc_single_host_vs_B": dba("B", "fajc_single_host"), "D4_full_oracle_vs_B": dba("B", "oracle"), "category_P_supported": {}}
for name in ("Adds new information", "Contradiction", "Direct paraphrase", "Logical conclusion"):
    m = cat.eq(name)
    stage2["category_P_supported"][name] = {"ani_all_vs_B": drate("B", "ani_all", m), "con_all_vs_B": drate("B", "con_all", m)}
print("stage 2:", json.dumps(stage2, indent=1))
out = {"role": "POST HOC / EXPLORATORY (protocol v1.0): descriptive bootstrap intervals; no tests; frozen results unchanged",
       "integrity_checks": checks, "stage1_no_labels": stage1, "stage2_labels": stage2,
       "inputs_sha256": {"requests": REQ_SHA, "results": sha(RES.read_bytes()), "manifest": sha(MAN.read_bytes()),
                         "vanilla_B_results": vb_hash, "identity_table": IDT_SHA}}
(D / "analysis_v1_0.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print("written", D / "analysis_v1_0.json")
