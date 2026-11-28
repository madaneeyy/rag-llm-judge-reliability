#!/usr/bin/env python
"""POST HOC / EXPLORATORY analyses of the frozen MEMERAG-EXT outer-test predictions (authorised 2026-11-28).

No model calls. Reads only the canonical identity table (hash-checked). Writes only to this directory.
A. Router-vs-specialist decomposition on the 587 routed sentences, by (assigned route, human router target).
B. VETO_POSTHOC composition: a specialist may only change Supported -> Not Supported.
C. PRECISION_ORACLE_POSTHOC: specialist verdict used only where assigned route == human target; else vanilla.
   (= the frozen router's correct special routes, with every false special route removed; recall unchanged.)
Uncertainty: 95% paired percentile bootstrap, query clusters resampled within outer fold, B = 10,000, seed 42.
No hypothesis tests; nothing joins any Holm family.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()
SRC = ROOT / "experiments/runs/fajc_rag/outer_test_evaluation_v1_0/evaluation_identity_table.parquet"
SRC_SHA = "6792b35e2d90c3b95abe71e2b3a1627b2da9f615a3342ae1628148427b8fd282"
OUT = ROOT / "paper/manuscript/posthoc_analyses_v1_0"
B, SEED = 10_000, 42
S, NS = "Supported", "Not Supported"
JUDGES = ["local_qwen3_8b", "gemini_3_5_flash_lite", "groq_gpt_oss_120b"]

assert hashlib.sha256(SRC.read_bytes()).hexdigest() == SRC_SHA, "identity table hash mismatch"
T = pd.read_parquet(SRC)
T["target"] = np.select([T.gold_fine_grained_factuality.eq("Adds new information"), T.gold_fine_grained_factuality.eq("Contradiction")],
                        ["ANI", "CON"], "NONE")
routed = T.routing_decision.isin(["ANI", "CON"])
# sanity: the stored FAJC verdict equals REPLACE_V1 recomputed from vanilla/specialist/route
rep = np.where(routed, T.specialist_verdict, T.vanilla_verdict)
assert (rep == T.fajc_verdict).all(), "REPLACE_V1 recomputation mismatch"
assert T.groupby("judge_id").size().eq(1352).all()

T["veto"] = np.where(routed & T.specialist_verdict.eq(NS), NS, T.vanilla_verdict)
T["oracle_precision"] = np.where(routed & T.routing_decision.eq(T.target), T.specialist_verdict, T.vanilla_verdict)


def cluster_counts(d, col):
    """Per query cluster: [n_gold_S, n_gold_NS, correct_on_S, correct_on_NS]."""
    g = d.gold_factuality
    c = d[col].eq(g)
    x = pd.DataFrame({"q": d.query_key, "f": d.outer_fold, "nS": g.eq(S), "nNS": g.eq(NS), "cS": c & g.eq(S), "cNS": c & g.eq(NS)})
    return x.groupby(["f", "q"])[["nS", "nNS", "cS", "cNS"]].sum()


def ba(m):  # m[..., 4]
    return 0.5 * (m[..., 2] / m[..., 0] + m[..., 3] / m[..., 1])


def boot_weights(index, rng):
    """(B, n_clusters) multiplicity matrix, resampling clusters within each fold."""
    folds = index.get_level_values(0).to_numpy()
    W = np.zeros((B, len(folds)))
    for f in np.unique(folds):
        idx = np.flatnonzero(folds == f)
        draws = rng.integers(0, len(idx), size=(B, len(idx)))
        for b in range(B):
            W[b, idx] += np.bincount(draws[b], minlength=len(idx))
    return W


def delta_ba(d, a, bcol, W):
    A, Bm = cluster_counts(d, a), cluster_counts(d, bcol)
    assert A.index.equals(Bm.index)
    pa, pb = ba(A.to_numpy(float).sum(0)), ba(Bm.to_numpy(float).sum(0))
    sa, sb = W @ A.to_numpy(float), W @ Bm.to_numpy(float)
    dd = ba(sb) - ba(sa)
    return {"ba_" + a: pa, "ba_" + bcol: pb, "delta": pb - pa, "ci95": [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))]}


res = {"role": "POST HOC / EXPLORATORY: not part of the frozen contract; descriptive bootstrap intervals only",
       "input_sha256": SRC_SHA, "bootstrap": {"B": B, "seed": SEED, "cluster": "query_key within outer_fold"}, "judges": {}}
for j in JUDGES:
    d = T[T.judge_id == j].reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    W = boot_weights(cluster_counts(d, "vanilla_verdict").index, rng)
    r = {}
    # A. decomposition on routed sentences
    rows = []
    for route in ("ANI", "CON"):
        for tgt in ("ANI", "CON", "NONE"):
            s = d[d.routing_decision.eq(route) & d.target.eq(tgt)]
            if len(s) == 0:
                continue
            v_ok, sp_ok = s.vanilla_verdict.eq(s.gold_factuality), s.specialist_verdict.eq(s.gold_factuality)
            rows.append({"route": route, "human_target": tgt, "n": len(s), "gold_NS": int(s.gold_factuality.eq(NS).sum()),
                         "vanilla_correct": int(v_ok.sum()), "specialist_correct": int(sp_ok.sum()),
                         "became_correct": int((~v_ok & sp_ok).sum()), "became_incorrect": int((v_ok & ~sp_ok).sum()),
                         "changed_NS_to_S": int((s.vanilla_verdict.eq(NS) & s.specialist_verdict.eq(S)).sum()),
                         "changed_S_to_NS": int((s.vanilla_verdict.eq(S) & s.specialist_verdict.eq(NS)).sum())})
    r["decomposition"] = rows
    # bootstrap CI for change in correct rate on correctly routed failures and on false special routes
    for name, mask in (("correctly_routed_failures", d.routing_decision.isin(["ANI", "CON"]) & d.routing_decision.eq(d.target)),
                       ("false_special_routes_target_NONE", d.routing_decision.isin(["ANI", "CON"]) & d.target.eq("NONE"))):
        s = d[mask]
        g = pd.DataFrame({"f": s.outer_fold, "q": s.query_key, "n": 1, "v": s.vanilla_verdict.eq(s.gold_factuality),
                          "sp": s.specialist_verdict.eq(s.gold_factuality)}).groupby(["f", "q"])[["n", "v", "sp"]].sum()
        full = cluster_counts(d, "vanilla_verdict").index
        g = g.reindex(full, fill_value=0).to_numpy(float)
        tot = W @ g
        ok = tot[:, 0] > 0
        diff = (tot[ok, 2] - tot[ok, 1]) / tot[ok, 0]
        n, v, sp = g.sum(0)
        r[name] = {"n": int(n), "vanilla_correct_rate": v / n, "specialist_correct_rate": sp / n,
                   "delta": (sp - v) / n, "ci95": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]}
    # B and C: alternative compositions vs vanilla (and REPLACE_V1 for reference)
    r["replace_v1_frozen"] = delta_ba(d, "vanilla_verdict", "fajc_verdict", W)
    r["veto_posthoc"] = delta_ba(d, "vanilla_verdict", "veto", W)
    r["precision_oracle_posthoc"] = delta_ba(d, "vanilla_verdict", "oracle_precision", W)
    r["n_changed"] = {c: int(d[c].ne(d.vanilla_verdict).sum()) for c in ("fajc_verdict", "veto", "oracle_precision")}
    res["judges"][j] = r
(OUT / "posthoc_results_v1_0.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
print("written", OUT / "posthoc_results_v1_0.json")
