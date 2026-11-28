#!/usr/bin/env python
"""Deterministic, read-only extraction of every number used in manuscript v1.0.

Reads ONLY the canonical MEMERAG-EXT outer-test evaluation artifacts (already computed and independently re-validated).
Computes nothing new from gold labels: every value is copied from, or a simple arithmetic combination of, values
stored in those artifacts (e.g. confusion-matrix row totals and router recall from stored counts).
Writes: supplementary/numbers_v1_0.json (with the SHA-256 of every input file).
Run from the repository root:  python paper/manuscript/submission_candidate_v1_0/supplementary/scripts/extract_numbers_v1_0.py
"""
import hashlib
import json
from pathlib import Path

ROOT = Path.cwd()
EV = ROOT / "experiments/runs/fajc_rag/outer_test_evaluation_v1_0"
OUT = ROOT / "paper/manuscript/submission_candidate_v1_0/supplementary/numbers_v1_0.json"
J = ("local_qwen3_8b", "gemini_3_5_flash_lite", "groq_gpt_oss_120b")
FILES = ["statistical_tests.json", "per_judge_metrics.json", "routing_diagnostics.json", "fold_metrics.json",
         "language_metrics.json", "cost_analysis.json", "data_integrity_report.json", "evaluation_contract.json"]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(n):
    return json.loads((EV / n).read_text(encoding="utf-8"))


st, pj, rd, fm, lm, ca, di = (load(n) for n in FILES[:7])
out = {"inputs_sha256": {f"experiments/runs/fajc_rag/outer_test_evaluation_v1_0/{n}": sha(EV / n) for n in FILES},
       "parameters": st["parameters"], "population": di["population"],
       "integrity": {k: di[k] for k in ("status", "checks_total", "checks_passed", "checks_failed")} | {"warnings": di["warnings"]},
       "judges": {}}
fam = st["primary_and_secondary_families"]
for j in J:
    p = pj["per_judge"][j]
    keep = ("accuracy", "balanced_accuracy", "cohen_kappa", "macro_f1", "supported_recall", "not_supported_recall",
            "supported_precision", "not_supported_precision", "tn_gold_ns_pred_ns", "fp_gold_ns_pred_s",
            "fn_gold_s_pred_ns", "tp_gold_s_pred_s")
    jt = st["per_judge_tests"][j]
    out["judges"][j] = {
        "vanilla": {k: p["vanilla"][k] for k in keep}, "fajc": {k: p["fajc"][k] for k in keep},
        "vanilla_ci95": {k: p["ci95"]["vanilla"][k] for k in ("balanced_accuracy", "cohen_kappa")},
        "tests": {m: fam[m]["per_judge"][j] for m in ("balanced_accuracy", "cohen_kappa", "accuracy", "macro_f1")},
        "delta_ci95_other": {k: jt["bootstrap_ci95_delta"][k] for k in ("not_supported_recall", "supported_recall")},
        "mcnemar": jt["mcnemar"], "transitions": p["transitions"],
        "context_group_sensitivity": st["sensitivity_context_group"][j],
        "failure_strata": [{k: s[k] for k in ("category", "role", "n", "routed_ani", "routed_con", "vanilla_p_pred_supported",
                                               "fajc_p_pred_supported", "delta_p_pred_supported", "delta_ci95")}
                           for s in pj["failure_strata"][j]],
        "routes": {r: {"n": v["n"], "gold_not_supported_share": v["gold_not_supported_share"],
                       "human_router_target_counts": v["human_router_target_counts"],
                       "vanilla_not_supported_recall": v["vanilla"]["not_supported_recall"],
                       "fajc_not_supported_recall": v["fajc"]["not_supported_recall"],
                       "vanilla_supported_recall": v["vanilla"]["supported_recall"],
                       "fajc_supported_recall": v["fajc"]["supported_recall"], "transitions": v["transitions"]}
                   for r, v in rd["routes"][j].items()},
        "folds": [{k: f[k] for k in ("outer_fold", "n", "vanilla_balanced_accuracy", "fajc_balanced_accuracy")}
                  for f in fm["folds"] if f["judge_id"] == j],
        "languages": [{k: f[k] for k in ("language", "n", "vanilla_balanced_accuracy", "fajc_balanced_accuracy")}
                      for f in lm["languages"] if f["judge_id"] == j],
        "cost": {k: ca["per_judge"][j][k] for k in ("llm_calls", "request_failure_records")},
    }
    vb = ca["per_judge"][j]["vanilla_baseline_all_rows"]
    sp = ca["per_judge"][j]["specialists_routed_rows"]
    out["judges"][j]["cost"]["vanilla_latency_mean_s"] = vb["latency_seconds_mean"]
    out["judges"][j]["cost"]["specialist_latency_mean_s"] = sp.get("latency_seconds_mean")
    out["judges"][j]["cost"]["vanilla_total_tokens"] = vb["total_tokens"]
    out["judges"][j]["cost"]["specialist_total_tokens"] = sp.get("total_tokens")
# routing confusion matrix (judge-independent): rows = human router target, cols = assigned route
r0 = rd["routes"][J[0]]
assert all(rd["routes"][j][r]["human_router_target_counts"] == r0[r]["human_router_target_counts"] for j in J for r in r0)
cm = {t: {r: r0[r]["human_router_target_counts"].get(t, 0) for r in ("ANI", "CON", "NONE")} for t in ("ANI", "CON", "NONE")}
rows = {t: sum(cm[t].values()) for t in cm}
cols = {r: sum(cm[t][r] for t in cm) for r in ("ANI", "CON", "NONE")}
out["routing_confusion"] = {
    "rows_human_target_cols_assigned_route": cm, "row_totals": rows, "col_totals": cols, "n": sum(rows.values()),
    "router_recall": {t: cm[t][t] / rows[t] for t in cm},
    "route_precision": {r: cm[r][r] / cols[r] for r in cols},
    "human_none_routed_special": cm["NONE"]["ANI"] + cm["NONE"]["CON"],
    "special_routes_with_target_none_share": (cm["NONE"]["ANI"] + cm["NONE"]["CON"]) / (cols["ANI"] + cols["CON"]),
    "failure_targets_routed_none": cm["ANI"]["NONE"] + cm["CON"]["NONE"],
}
out["cross_judge_mean_delta_ba"] = pj["cross_judge_descriptive"]
out["nli_router_runtime"] = ca["nli_router_runtime"]
OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print("written", OUT, sha(OUT))
