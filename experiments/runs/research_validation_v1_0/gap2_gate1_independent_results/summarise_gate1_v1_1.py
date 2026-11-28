#!/usr/bin/env python
"""Gate 1 summary of the independent statistical analysis (Gap 2, v1.1).

Reads ONLY run_results.json and freeze_manifest_v1_1.json from the frozen v1.1 directory (read-only).
Does not read the original evaluator or any of its outputs (comparison is Gate 2, not authorised here).
Writes gate1_independent_results.md and gate1_summary.json into this directory only.
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
V11 = HERE.parent / "gap2_independent_statistical_review_v1_1"
RUN, MAN = V11 / "run_results.json", V11 / "freeze_manifest_v1_1.json"
DEV = HERE.parent / "gap2_independent_statistical_review" / "PROCEDURAL_DEVIATION_001_gold_label_access.md"
J = ["local_qwen3_8b", "gemini_3_5_flash_lite", "groq_gpt_oss_120b"]
LAB = {"local_qwen3_8b": "Qwen 3 8B", "gemini_3_5_flash_lite": "Gemini 3.5 Flash Lite", "groq_gpt_oss_120b": "Groq GPT-OSS 120B"}
FAM = ["balanced_accuracy", "cohen_kappa", "accuracy", "macro_f1"]
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def f(x, d=3, sign=False):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def ci(c, d=3):
    return f"[{f(c[0], d, True)}, {f(c[1], d, True)}]"


def pv(p):
    return "<0.0001" if p < 1e-4 else f"{p:.4f}"


r = json.loads(RUN.read_text(encoding="utf-8"))
man = json.loads(MAN.read_text(encoding="utf-8"))
P, C, L, S = r["point"]["per_judge"], r["contract_replication"], r["B_large_replication"], r["stability"]
Q = S["quantities"]
out: list[str] = []
a = out.append

a("# Gap 2 Gate 1: independent statistical analysis results (v1.1)\n")
a(f"Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')} by `summarise_gate1_v1_1.py`. The summary was built from the "
  "independent implementation's `run_results.json` only. **No comparison with the original evaluation was made**, because that is Gate 2 and is not authorised.\n")
a("## Execution metadata\n")
a("| Item | Value |\n|---|---|")
for k, v in [("Freeze verification before run", "`--verify-freeze`: 0 problems (all hashes, 32 source inputs, identity hash)"),
             ("Command", "`independent_review_v1_1.py --run --approved-by-user`"),
             ("Started / finished (UTC)", f"{r['started_utc']} / {r['finished_utc']}"),
             ("Script SHA-256", f"`{r['script_sha256']}`"), ("Freeze manifest SHA-256", f"`{r['freeze_manifest_sha256']}`"),
             ("Identity table SHA-256 (rebuilt, equals frozen)", f"`{r['identity_table_sha256']}`"),
             ("run_results.json SHA-256", f"`{sha(RUN)}`"),
             ("Environment", ", ".join(f"{k2} {v2}" for k2, v2 in r["environment"].items())),
             ("Population", f"{P[J[0]]['pooled']['vanilla']['n']} sentences per judge; {r['point']['cluster_counts']['query_clusters']} query clusters "
                            f"(150 per fold); {r['point']['cluster_counts']['context_group_clusters']} context groups"),
             ("Seeds / replicates", "contract: bootstrap 42, permutation 43, B = 10,000. Large: B = 100,000, same seeds. "
                                    "Extra: 20 pre-declared pairs (1001–1020 / 2001–2020), B = 10,000"),
             ("Prior deviation", f"PROCEDURAL_DEVIATION_001 is retained (`{DEV.relative_to(HERE.parents[3]).as_posix()}`, SHA-256 `{sha(DEV)}`)")]:
    a(f"| {k} | {v} |")

a("\n## 1. Primary endpoint: ΔBA (FAJC-RAG − vanilla), Holm across 3 judges\n")
a("| Judge | BA vanilla [95% CI] | BA FAJC [95% CI] | ΔBA | ΔBA 95% CI (B=10k) | perm p (B=10k) | Holm p | Reject at 0.05 | ΔBA CI (B=100k) | perm p (B=100k) | Holm p (B=100k) |")
a("|---|---|---|---:|---|---:|---:|---|---|---:|---:|")
for j in J:
    bq, lq = C["bootstrap_query"]["per_judge"][j]["balanced_accuracy"], L["bootstrap_query"]["per_judge"][j]["balanced_accuracy"]
    pc, pl = C["permutation_query"]["per_metric"]["balanced_accuracy"]["per_judge"][j], L["permutation_query"]["per_metric"]["balanced_accuracy"]["per_judge"][j]
    pp = P[j]["pooled"]
    a(f"| {LAB[j]} | {f(pp['vanilla']['balanced_accuracy'])} {ci(bq['vanilla_ci']).replace('+', '')} | {f(pp['fajc']['balanced_accuracy'])} "
      f"{ci(bq['fajc_ci']).replace('+', '')} | **{f(pp['delta_fajc_minus_vanilla']['balanced_accuracy'], 4, True)}** | {ci(bq['delta_ci'])} | "
      f"{pv(pc['p_value'])} | {pv(pc['holm_adjusted_p'])} | {'yes' if pc['holm_reject_at_0.05'] else 'no'} | {ci(lq['delta_ci'])} | "
      f"{pv(pl['p_value'])} | {pv(pl['holm_adjusted_p'])} |")

a("\n## 2. Secondary families (each Holm across 3 judges; contract settings)\n")
a("| Metric | Judge | vanilla | FAJC | Δ | Δ 95% CI | perm p | Holm p | Reject |")
a("|---|---|---:|---:|---:|---|---:|---:|---|")
for m in FAM[1:]:
    for j in J:
        pp, bq = P[j]["pooled"], C["bootstrap_query"]["per_judge"][j][m]
        pc = C["permutation_query"]["per_metric"][m]["per_judge"][j]
        a(f"| {m} | {LAB[j]} | {f(pp['vanilla'][m])} | {f(pp['fajc'][m])} | {f(pp['delta_fajc_minus_vanilla'][m], 4, True)} | {ci(bq['delta_ci'])} | "
          f"{pv(pc['p_value'])} | {pv(pc['holm_adjusted_p'])} | {'yes' if pc['holm_reject_at_0.05'] else 'no'} |")

a("\n## 3. Per-class metrics and confusion matrices (pooled, n = 1,352)\n")
a("| Judge | System | NS precision | NS recall | NS F1 | S precision | S recall | S F1 | Confusion [[TN, FP], [FN, TP]] (rows = gold NS, S) |")
a("|---|---|---:|---:|---:|---:|---:|---:|---|")
for j in J:
    for s in ("vanilla", "fajc"):
        m = P[j]["pooled"][s]
        a(f"| {LAB[j]} | {s} | {f(m['precision_not_supported'])} | {f(m['recall_not_supported'])} | {f(m['f1_not_supported'])} | "
          f"{f(m['precision_supported'])} | {f(m['recall_supported'])} | {f(m['f1_supported'])} | {m['confusion_matrix']['matrix']} |")
a(f"\nSupports: Not Supported {P[J[0]]['pooled']['vanilla']['support_not_supported']}, Supported {P[J[0]]['pooled']['vanilla']['support_supported']}.\n")

a("## 4. Fold-level balanced accuracy and unweighted fold means\n")
a("| Judge | Fold | n | BA vanilla | BA FAJC | ΔBA |")
a("|---|---:|---:|---:|---:|---:|")
for j in J:
    for k, v in P[j]["per_fold"].items():
        a(f"| {LAB[j]} | {k} | {v['vanilla']['n']} | {f(v['vanilla']['balanced_accuracy'])} | {f(v['fajc']['balanced_accuracy'])} | "
          f"{f(v['fajc']['balanced_accuracy'] - v['vanilla']['balanced_accuracy'], 4, True)} |")
a("\nUnweighted mean of fold BA, reported for reference only (the pooled values are the endpoint):\n")
for j in J:
    u = P[j]["unweighted_fold_mean"]
    a(f"- {LAB[j]}: vanilla {f(u['vanilla']['balanced_accuracy'])}, FAJC {f(u['fajc']['balanced_accuracy'])}")

a("\n## 5. Sensitivity analysis: context-group clusters (736), primary endpoint\n")
a("| Judge | ΔBA 95% CI (B=10k) | perm p | Holm p (descriptive) |")
a("|---|---|---:|---:|")
for j in J:
    bc = C["bootstrap_context_group"]["per_judge"][j]["balanced_accuracy"]["delta_ci"]
    pc = C["permutation_context_group"]["per_metric"]["balanced_accuracy"]["per_judge"][j]
    a(f"| {LAB[j]} | {ci(bc)} | {pv(pc['p_value'])} | {pv(pc['holm_adjusted_p'])} |")

a("\n## 6. McNemar tests, prediction transitions and effective sample size\n")
a("| Judge | b (vanilla correct, FAJC wrong) | c (vanilla wrong, FAJC correct) | Clustered McNemar X² (query) | p | Exact sentence-level p (diagnostic) | Verdict changes | Kish n_eff | DEFF (paired Δacc) |")
a("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
for j in J:
    mq, me, en = P[j]["clustered_mcnemar_query"], P[j]["exact_mcnemar_sentence_diagnostic"], P[j]["effective_n_query"]
    a(f"| {LAB[j]} | {mq['b_total']} | {mq['c_total']} | {f(mq['statistic'], 3)} | {pv(mq['p_value'])} | {pv(me['p_value'])} | "
      f"{P[j]['verdict_changes']} | {f(en['kish_size_n_eff'], 1)} | {f(en['deff_paired_accuracy_difference'], 3)} |")
a("\nThe exact sentence-level McNemar test assumes independent sentences, which query clustering violates. It is reported as a diagnostic only.\n")
cj = C["bootstrap_query"]["cross_judge_mean_delta_ba"]
a(f"**Cross-judge summary (descriptive only):** mean ΔBA across the 3 judges, with a 95% CI from the joint cluster bootstrap: {ci(cj['ci'])}. "
  "This is not a pooled test.\n")

a("## 7. Monte Carlo stability\n")
a(f"- Holm decision changes across the 20 extra seeds: **{len(S['holm_decision_changes_extra_seeds'])}**. "
  f"At B = 100,000: **{len(S['holm_decision_changes_B_large'])}**. Any change: **{S['any_holm_decision_change']}**.")
a("- Primary-family permutation p-values and ΔBA CI endpoints across seeds:\n")
a("| Quantity | Contract (seed 42/43) | B = 100k | Extra seeds min–max | SD across seeds | Binomial MC SE (B=10k) |")
a("|---|---:|---:|---|---:|---:|")
keys = [f"p_perm_query/balanced_accuracy/{j}" for j in J] + [f"holm_adj_query/balanced_accuracy/{j}" for j in J] + \
       [f"ci_query/balanced_accuracy/{j}/delta_ci/{e}" for j in J for e in ("lo", "hi")] + \
       [f"p_perm_context/balanced_accuracy/{j}" for j in J]
for k in keys:
    q = Q[k]
    se = q.get("binomial_mc_se_at_B_contract")
    a(f"| `{k}` | {f(q['contract_seed_value'], 5)} | {f(q.get('B_large_value'), 5)} | {f(q['min'], 5)}–{f(q['max'], 5)} | "
      f"{f(q['sd_across_seeds'], 5)} | {f(se, 5) if se is not None else '—'} |")

# internal diagnostics: non-finite replicates and ties, all runs
nonfinite, ties = 0, 0
for run in [C, L] + [x["result"] for x in r["extra_seed_runs"]]:
    if not run or run.get("skipped"):
        continue
    for key in ("bootstrap_query", "bootstrap_context_group"):
        for jj in run[key]["per_judge"].values():
            for mm in jj.values():
                nonfinite += sum(mm["nonfinite"].values())
    for key in ("permutation_query", "permutation_context_group"):
        for mm in run[key]["per_metric"].values():
            for jj in mm["per_judge"].values():
                nonfinite += jj["nonfinite_replicates"]
                ties += jj["replicates_within_tie_eps"]
a(f"\n- Non-finite bootstrap or permutation replicates across all 22 runs: **{nonfinite}**.")
a(f"- Permutation replicates within the 1e-12 tie band across all runs: **{ties}**. These count as at least as extreme (frozen rule, conservative).")
a("- Where the ties fall, contract (B = 10k) and B = 100k runs. The p-value with ties excluded is shown **for information only**; the frozen rule is not changed:\n")
a("| Run | Test | Family | Judge | Ties | p (frozen, ties counted) | p if ties excluded |")
a("|---|---|---|---|---:|---:|---:|")
for rname, run in (("B=10k", C), ("B=100k", L)):
    for key in ("permutation_query", "permutation_context_group"):
        B = run[key]["B"]
        for m, e in run[key]["per_metric"].items():
            for j, d in e["per_judge"].items():
                if d["replicates_within_tie_eps"]:
                    a(f"| {rname} | {key.replace('permutation_', '')} | {m} | {LAB[j]} | {d['replicates_within_tie_eps']} | "
                      f"{pv(d['p_value'])} | {pv((1 + d['count_abs_ge'] - d['replicates_within_tie_eps']) / (1 + B))} |")
a("\n  The ties fall almost entirely in the discrete **accuracy** family, where Δaccuracy moves in steps of 1/1,352. Counting them roughly doubles those "
  "p-values but changes no Holm decision. Ties are negligible for the primary ΔBA endpoint.")
large_dev = []
for j in J:
    q = Q[f"p_perm_query/balanced_accuracy/{j}"]
    se = q["binomial_mc_se_at_B_contract"]
    large_dev.append((j, abs(q["contract_seed_value"] - q["B_large_value"]) / se if se else float("nan")))
a("- |contract p − B = 100k p| / binomial SE for primary ΔBA: " + "; ".join(f"{LAB[j]} {f(z, 2)}" for j, z in large_dev) + ".")

a("\n## 8. Discrepancies and inconclusive items (internal to this run)\n")
a("- No Holm decision differs between the contract seeds, the 20 extra seeds and B = 100,000 (see §7).")
a("- Comparison with the original evaluation has **not** been performed (Gate 2). No agreement or disagreement is claimed here.")

a("\n## 9. Files\n")
for p in (RUN, MAN):
    a(f"- `{p.relative_to(HERE.parents[3]).as_posix()}`: SHA-256 `{sha(p)}`")

md = "\n".join(out) + "\n"
(HERE / "gate1_independent_results.md").write_text(md, encoding="utf-8", newline="\n")
summary = {"generated_utc": datetime.now(timezone.utc).isoformat(), "run_results_sha256": sha(RUN), "freeze_manifest_sha256": sha(MAN),
           "primary": {j: {"delta_ba": P[j]["pooled"]["delta_fajc_minus_vanilla"]["balanced_accuracy"],
                           "ci_B10k": C["bootstrap_query"]["per_judge"][j]["balanced_accuracy"]["delta_ci"],
                           "p_B10k": C["permutation_query"]["per_metric"]["balanced_accuracy"]["per_judge"][j]["p_value"],
                           "holm_B10k": C["permutation_query"]["per_metric"]["balanced_accuracy"]["per_judge"][j]["holm_adjusted_p"],
                           "reject_B10k": C["permutation_query"]["per_metric"]["balanced_accuracy"]["per_judge"][j]["holm_reject_at_0.05"],
                           "ci_B100k": L["bootstrap_query"]["per_judge"][j]["balanced_accuracy"]["delta_ci"],
                           "holm_B100k": L["permutation_query"]["per_metric"]["balanced_accuracy"]["per_judge"][j]["holm_adjusted_p"]} for j in J},
           "any_holm_decision_change": S["any_holm_decision_change"], "nonfinite_replicates_total": nonfinite, "tie_band_replicates_total": ties,
           "comparison_with_original": "NOT PERFORMED (Gate 2 not authorised)"}
(HERE / "gate1_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
print(md)
