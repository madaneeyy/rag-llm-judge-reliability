#!/usr/bin/env python
"""Gap 2 Gate 2: explicit-key, read-only comparison of the independent v1.1 results with the original evaluation.

Why this exists: the frozen v1.1 `--compare` matcher is value-blind and key-heuristic; on the original output layout it
returned INCONCLUSIVE (ambiguous / not-found keys; no FAIL). This script matches each quantity by its DOCUMENTED key in
both outputs and applies the FROZEN v1.1 tolerance functions (point_tol, mc_tol_ci, mc_tol_p), imported unchanged from
independent_review_v1_1.py (its main() is not executed). It does not change any method, seed or tolerance.

Reads (read-only): the original evaluation's per_judge_metrics.json, statistical_tests.json, fold_metrics.json;
the independent run_results.json; the frozen v1.1 freeze manifest. Writes only into this directory.

Classification per item:
  EXACT              |Δ| <= 1e-12 (or equal integers / identical decisions)
  ROUNDING_ONLY      |Δ| within the decimal-rounding tolerance of the stored reference but > 1e-12
  EXPECTED_METHOD    Monte Carlo quantity from independent RNG streams, within the frozen PASS band
  INVESTIGATE        Monte Carlo quantity between the frozen PASS and FAIL bands (frozen protocol: INCONCLUSIVE)
  UNEXPECTED         beyond the frozen FAIL band, or a deterministic quantity that differs
  NOT_COMPARABLE     quantity exists in only one output, or definitions differ
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
V11 = HERE.parent / "gap2_independent_statistical_review_v1_1"
EVAL = ROOT / "experiments/runs/fajc_rag/outer_test_evaluation_v1_0"
J = ["local_qwen3_8b", "gemini_3_5_flash_lite", "groq_gpt_oss_120b"]
LAB = {"local_qwen3_8b": "Qwen 3 8B", "gemini_3_5_flash_lite": "Gemini 3.5 Flash Lite", "groq_gpt_oss_120b": "Groq GPT-OSS 120B"}
FAM = ["balanced_accuracy", "cohen_kappa", "accuracy", "macro_f1"]
POINT_METRICS = ["accuracy", "balanced_accuracy", "cohen_kappa", "macro_precision", "macro_recall", "macro_f1"]
PER_CLASS = {  # original key -> independent key
    "not_supported_precision": "precision_not_supported", "not_supported_recall": "recall_not_supported",
    "not_supported_f1": "f1_not_supported", "supported_precision": "precision_supported",
    "supported_recall": "recall_supported", "supported_f1": "f1_supported"}
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()

spec = importlib.util.spec_from_file_location("ir11_frozen", V11 / "independent_review_v1_1.py")
M = importlib.util.module_from_spec(spec)
sys.modules["ir11_frozen"] = M
spec.loader.exec_module(M)  # definitions only; main() not called
assert M.sha256_file(V11 / "independent_review_v1_1.py") == json.loads((V11 / "freeze_manifest_v1_1.json").read_text())["script_sha256"]

orig_pj = json.loads((EVAL / "per_judge_metrics.json").read_text(encoding="utf-8"))
orig_st = json.loads((EVAL / "statistical_tests.json").read_text(encoding="utf-8"))
orig_fm = json.loads((EVAL / "fold_metrics.json").read_text(encoding="utf-8"))
ind = json.loads((V11 / "run_results.json").read_text(encoding="utf-8"))
IP, IC, IS = ind["point"]["per_judge"], ind["contract_replication"], ind["stability"]["quantities"]
OP, OS = orig_pj["per_judge"], orig_st

items: list[dict] = []


def add(section, name, mine, ref, kind, sd_key=None, note=""):
    it = {"section": section, "item": name, "independent": mine, "original": ref, "kind": kind, "note": note}
    if mine is None or ref is None:
        it["class"] = "NOT_COMPARABLE"
        items.append(it)
        return
    if kind == "count" or kind == "decision":
        it["class"] = "EXACT" if mine == ref else "UNEXPECTED"
    elif kind == "point":
        d = abs(float(mine) - float(ref))
        it["abs_diff"] = d
        tol = M.point_tol(ref)
        it["class"] = "EXACT" if d <= 1e-12 else ("ROUNDING_ONLY" if d <= tol else "UNEXPECTED")
    elif kind in ("ci", "p"):
        d = abs(float(mine) - float(ref))
        it["abs_diff"] = d
        if d <= 1e-12:
            it["class"] = "EXACT"
        else:
            if kind == "ci":
                sd = IS.get(sd_key, {}).get("sd_across_seeds") if sd_key else None
                if sd is None:
                    it["class"] = "NOT_COMPARABLE"
                    it["note"] += " (no frozen Monte Carlo SD for this quantity)"
                    items.append(it)
                    return
                tol = M.mc_tol_ci(sd)
            else:
                tol = M.mc_tol_p(float(mine), M.B_CONTRACT, M.B_CONTRACT)
            it["tolerance_pass"], it["tolerance_fail"] = tol["pass"], tol["fail"]
            it["class"] = "EXPECTED_METHOD" if d <= tol["pass"] else ("UNEXPECTED" if d > tol["fail"] else "INVESTIGATE")
    items.append(it)


for j in J:
    for s, ss in (("vanilla", "vanilla"), ("fajc", "fajc")):
        for m in POINT_METRICS:
            add("pooled point", f"{j}/{s}/{m}", IP[j]["pooled"][ss][m], OP[j][s][m], "point")
        for om, im in PER_CLASS.items():
            add("per-class", f"{j}/{s}/{om}", IP[j]["pooled"][ss][im], OP[j][s][om], "point")
        cm = IP[j]["pooled"][ss]["confusion_matrix"]["matrix"]
        for name, mine, ok in (("TN", cm[0][0], "tn_gold_ns_pred_ns"), ("FP", cm[0][1], "fp_gold_ns_pred_s"),
                               ("FN", cm[1][0], "fn_gold_s_pred_ns"), ("TP", cm[1][1], "tp_gold_s_pred_s")):
            add("confusion", f"{j}/{s}/{name}", int(mine), int(round(OP[j][s][ok])), "count")
        add("counts", f"{j}/{s}/support_not_supported", IP[j]["pooled"][ss]["support_not_supported"], int(round(OP[j][s]["support_not_supported"])), "count")
        add("counts", f"{j}/{s}/support_supported", IP[j]["pooled"][ss]["support_supported"], int(round(OP[j][s]["support_supported"])), "count")
    for m in POINT_METRICS:
        add("pooled delta", f"{j}/delta/{m}", IP[j]["pooled"]["delta_fajc_minus_vanilla"][m], OP[j]["delta_fajc_minus_vanilla"][m], "point")
    # bootstrap CIs (query clusters): vanilla, fajc, delta for all point metrics that both report
    for m in POINT_METRICS:
        for s_ind, s_orig in (("vanilla_ci", "vanilla"), ("fajc_ci", "fajc"), ("delta_ci", "delta_fajc_minus_vanilla")):
            mine = IC["bootstrap_query"]["per_judge"][j][m][s_ind]
            ref = OP[j]["ci95"][s_orig][m]
            for e, idx in (("lo", 0), ("hi", 1)):
                add("bootstrap CI (query)", f"{j}/{s_orig}/{m}/{e}", mine[idx], ref[idx], "ci", f"ci_query/{m}/{j}/{s_ind}/{e}")
    # permutation p, Holm p and decisions per family
    for m in FAM:
        fam = OS["primary_and_secondary_families"][m]["per_judge"][j]
        ip = IC["permutation_query"]["per_metric"][m]["per_judge"][j]
        add("permutation (query)", f"{j}/{m}/observed_delta", ip["observed_delta"], fam["observed_delta"], "point")
        add("permutation (query)", f"{j}/{m}/p_raw", ip["p_value"], fam["p_raw"], "p")
        add("Holm", f"{j}/{m}/p_holm", ip["holm_adjusted_p"], fam["p_holm"], "p")
        add("Holm", f"{j}/{m}/reject_0.05", bool(ip["holm_reject_at_0.05"]), bool(fam["reject_h0_at_0_05"]), "decision",
            note="independent rule adj<=0.05; original adj<0.05")
    # McNemar
    om, im = OS["per_judge_tests"][j]["mcnemar"], IP[j]
    add("McNemar", f"{j}/b", im["clustered_mcnemar_query"]["b_total"], om["discordant_vanilla_correct_fajc_wrong"], "count")
    add("McNemar", f"{j}/c", im["clustered_mcnemar_query"]["c_total"], om["discordant_vanilla_wrong_fajc_correct"], "count")
    add("McNemar", f"{j}/clustered_chi2", im["clustered_mcnemar_query"]["statistic"], om["clustered_mcnemar_durkalski_2003"]["chi2_df1"], "point")
    add("McNemar", f"{j}/clustered_p", im["clustered_mcnemar_query"]["p_value"], om["clustered_mcnemar_durkalski_2003"]["p_value"], "point")
    add("McNemar", f"{j}/exact_sentence_p", im["exact_mcnemar_sentence_diagnostic"]["p_value"], om["exact_mcnemar_sentence_level"]["p_two_sided"], "point")
    # context-group sensitivity (primary endpoint)
    sg = OS["sensitivity_context_group"][j]
    add("context-group sensitivity", f"{j}/delta_ba", IP[j]["pooled"]["delta_fajc_minus_vanilla"]["balanced_accuracy"], sg["delta_balanced_accuracy"], "point")
    for e, idx in (("lo", 0), ("hi", 1)):
        add("context-group sensitivity", f"{j}/delta_ba_ci/{e}", IC["bootstrap_context_group"]["per_judge"][j]["balanced_accuracy"]["delta_ci"][idx],
            sg["delta_balanced_accuracy_ci95"][idx], "ci", f"ci_context/balanced_accuracy/{j}/delta_ci/{e}")
    add("context-group sensitivity", f"{j}/perm_p", IC["permutation_context_group"]["per_metric"]["balanced_accuracy"]["per_judge"][j]["p_value"],
        sg["permutation_p_two_sided"], "p")
    # transitions
    ot, it_ = OP[j]["transitions"], IP[j]["correctness_transitions"]
    for o, i in (("incorrect_to_correct", "wrong_to_correct"), ("correct_to_incorrect", "correct_to_wrong"),
                 ("both_correct", "both_correct"), ("both_wrong", "both_wrong")):
        add("transitions", f"{j}/{o}", it_[i], ot[o], "count")
    add("transitions", f"{j}/verdict_changes", IP[j]["verdict_changes"], ot["n"] - ot["verdict_unchanged"], "count")
    # unweighted fold means
    for s in ("vanilla", "fajc"):
        for m in ("balanced_accuracy", "cohen_kappa", "accuracy", "macro_f1"):
            add("unweighted fold mean", f"{j}/{s}/{m}", IP[j]["unweighted_fold_mean"][s][m], OP[j]["unweighted_mean_of_fold_metrics"][f"{s}_{m}"], "point")
    # effective n: independent only
    add("effective n", f"{j}/kish_n_eff", IP[j]["effective_n_query"]["kish_size_n_eff"], None, "point", note="computed only by the independent review")

# fold-level points (original fold_metrics rows)
rows = {(r_["judge_id"], int(r_["outer_fold"])): r_ for r_ in orig_fm["folds"]}
for j in J:
    for k in range(5):
        r_ = rows[(j, k)]
        f_ = IP[j]["per_fold"][str(k)]
        add("fold", f"{j}/fold{k}/n", f_["vanilla"]["n"], int(r_["n"]), "count")
        for s in ("vanilla", "fajc"):
            for m in POINT_METRICS:
                add("fold", f"{j}/fold{k}/{s}/{m}", f_[s][m], r_[f"{s}_{m}"], "point")
            for om_, im_ in PER_CLASS.items():
                add("fold", f"{j}/fold{k}/{s}/{om_}", f_[s][im_], r_[f"{s}_{om_}"], "point")
        add("fold", f"{j}/fold{k}/delta_ba_ci", None, [r_["delta_balanced_accuracy_ci95_low"], r_["delta_balanced_accuracy_ci95_high"]], "ci",
            note="fold-level bootstrap CIs computed only by the original evaluator")

# cross-judge descriptive
cj = IC["bootstrap_query"]["cross_judge_mean_delta_ba"]["ci"]
for e, idx in (("lo", 0), ("hi", 1)):
    add("cross-judge (descriptive)", f"mean_delta_ba_ci/{e}", cj[idx], orig_pj["cross_judge_descriptive"]["ci95_joint_cluster_bootstrap"][idx], "ci",
        f"ci_query/cross_judge_mean_delta_ba/{e}")

cls = Counter(i["class"] for i in items)
by_sec = {}
for i in items:
    by_sec.setdefault(i["section"], Counter())[i["class"]] += 1
unexpected = [i for i in items if i["class"] in ("UNEXPECTED", "INVESTIGATE")]
inputs = {p.relative_to(ROOT).as_posix(): sha(p) for p in (EVAL / "per_judge_metrics.json", EVAL / "statistical_tests.json",
                                                         EVAL / "fold_metrics.json", V11 / "run_results.json",
                                                         V11 / "freeze_manifest_v1_1.json", V11 / "independent_review_v1_1.py",
                                                         V11 / "comparison_report.json")}
out = {"created_utc": datetime.now(timezone.utc).isoformat(), "script_sha256": sha(Path(__file__)), "input_sha256": inputs,
       "tolerances": "frozen v1.1 point_tol / mc_tol_ci (4√2·sd_seed PASS, 8√2·sd_seed FAIL) / mc_tol_p (4·SE PASS, 8·SE FAIL)",
       "class_counts": dict(cls), "by_section": {k: dict(v) for k, v in by_sec.items()},
       "unexpected_or_investigate": unexpected, "items": items}
(HERE / "gate2_explicit_comparison.json").write_text(json.dumps(out, indent=2, default=str) + "\n", encoding="utf-8", newline="\n")
print(json.dumps({"class_counts": dict(cls), "by_section": {k: dict(v) for k, v in by_sec.items()},
                  "n_unexpected_or_investigate": len(unexpected)}, indent=1))
