#!/usr/bin/env python
"""Render the Gate 2 comparison report (Markdown) from gate2_explicit_comparison.json + the frozen comparator output.
Read-only with respect to every input; writes gate2_comparison_report.md in this directory only."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
V11 = HERE.parent / "gap2_independent_statistical_review_v1_1"
X = json.loads((HERE / "gate2_explicit_comparison.json").read_text(encoding="utf-8"))
F = json.loads((V11 / "comparison_report.json").read_text(encoding="utf-8"))
I = {f'{i["section"]}:{i["item"]}': i for i in X["items"]}  # section-qualified keys (no collisions)
J = ["local_qwen3_8b", "gemini_3_5_flash_lite", "groq_gpt_oss_120b"]
LAB = {"local_qwen3_8b": "Qwen 3 8B", "gemini_3_5_flash_lite": "Gemini 3.5 Flash Lite", "groq_gpt_oss_120b": "Groq GPT-OSS 120B"}
f4 = lambda x: "n/a" if x is None else f"{x:.4f}"
f6 = lambda x: "n/a" if x is None else f"{x:+.6f}"


def row(key):
    i = I[key]
    return i["independent"], i["original"], i["class"]


L = []
a = L.append
a("# Gap 2 Gate 2: independent v1.1 results vs original FAJC-RAG evaluation\n")
a(f"Rendered from `gate2_explicit_comparison.json` (created {X['created_utc']}). Tolerances are the frozen v1.1 functions: {X['tolerances']}.\n")
a("## 0. Verdicts\n")
a("**Frozen comparator** (`independent_review_v1_1.py --compare --approved-by-user`): overall **" + F["overall"] + "**.")
fc = Counter((v.get("component"), v.get("status")) for v in F["items"].values())
a("\n| Component | Frozen verdict | Item statuses |\n|---|---|---|")
for comp, c in F["components"].items():
    st = {s: n for (cc, s), n in fc.items() if cc == comp}
    a(f"| {comp} | {c['verdict'] if isinstance(c, dict) else c} | {st} |")
a("\nThe frozen comparator's INCONCLUSIVE verdict comes **only from key matching**: 0 items FAILED. "
  "Its value-blind matcher could not map 54 pooled items, which were ambiguous because the original nests CIs under `ci95`, a token the frozen exclusion list does not recognise. "
  "Another 315 items were NOT_FOUND because fold rows, CIs, McNemar and p-values sit under different key names. "
  "That verdict is preserved unchanged.\n")
cc = X["class_counts"]
a(f"**Explicit-key comparison** (`gate2_explicit_comparison.py`, read-only, frozen tolerances): {sum(cc.values())} items. "
  + ", ".join(f"{k} {v}" for k, v in cc.items()) + f". **UNEXPECTED: {cc.get('UNEXPECTED', 0)}. INVESTIGATE: {cc.get('INVESTIGATE', 0)}.**\n")
a("| Section | " + " | ".join(["EXACT", "ROUNDING_ONLY", "EXPECTED_METHOD", "INVESTIGATE", "UNEXPECTED", "NOT_COMPARABLE"]) + " |")
a("|---|" + "---:|" * 6)
for s, c in X["by_section"].items():
    a(f"| {s} | " + " | ".join(str(c.get(k, 0)) for k in ["EXACT", "ROUNDING_ONLY", "EXPECTED_METHOD", "INVESTIGATE", "UNEXPECTED", "NOT_COMPARABLE"]) + " |")

a("\n## 1. Primary endpoint: balanced accuracy\n")
a("| Judge | Quantity | Independent | Original | |Δ| | Class |\n|---|---|---:|---:|---:|---|")
for j in J:
    for lab, key in (("BA vanilla", f"pooled point:{j}/vanilla/balanced_accuracy"), ("BA FAJC", f"pooled point:{j}/fajc/balanced_accuracy"),
                     ("ΔBA", f"pooled delta:{j}/delta/balanced_accuracy"),
                     ("ΔBA CI low", f"bootstrap CI (query):{j}/delta_fajc_minus_vanilla/balanced_accuracy/lo"), ("ΔBA CI high", f"bootstrap CI (query):{j}/delta_fajc_minus_vanilla/balanced_accuracy/hi"),
                     ("perm p", f"permutation (query):{j}/balanced_accuracy/p_raw"), ("Holm p", f"Holm:{j}/balanced_accuracy/p_holm"),
                     ("reject at 0.05", f"Holm:{j}/balanced_accuracy/reject_0.05")):
        i = I[key]
        d = i.get("abs_diff")
        v = (lambda x: str(x)) if lab == "reject at 0.05" else f4 if "p" in lab else f6
        a(f"| {LAB[j]} | {lab} | {v(i['independent'])} | {v(i['original'])} | {'' if d is None else f'{d:.2e}'} | {i['class']} |")

a("\n## 2. Secondary families (Δ, permutation p, Holm p, decision)\n")
a("| Judge | Metric | Δ independent | Δ original | p ind / orig | Holm ind / orig | Decision ind / orig | Classes |\n|---|---|---:|---:|---|---|---|---|")
for j in J:
    for m in ("cohen_kappa", "accuracy", "macro_f1"):
        d, p, h, r = I[f"pooled delta:{j}/delta/{m}"], I[f"permutation (query):{j}/{m}/p_raw"], I[f"Holm:{j}/{m}/p_holm"], I[f"Holm:{j}/{m}/reject_0.05"]
        a(f"| {LAB[j]} | {m} | {f6(d['independent'])} | {f6(d['original'])} | {f4(p['independent'])} / {f4(p['original'])} | "
          f"{f4(h['independent'])} / {f4(h['original'])} | {r['independent']} / {r['original']} | {d['class']}, {p['class']}, {h['class']}, {r['class']} |")

a("\n## 3. Confusion matrices and per-class metrics\n")
cls = Counter(i["class"] for i in X["items"] if i["section"] in ("confusion", "per-class", "counts"))
a(f"All {sum(cls.values())} confusion cells, supports and per-class precision, recall and F1 items (3 judges × 2 systems): {dict(cls)}.\n")
a("| Judge | System | [[TN, FP], [FN, TP]] independent | original | Class |\n|---|---|---|---|---|")
for j in J:
    for s in ("vanilla", "fajc"):
        ind = [[I[f"confusion:{j}/{s}/TN"]["independent"], I[f"confusion:{j}/{s}/FP"]["independent"]], [I[f"confusion:{j}/{s}/FN"]["independent"], I[f"confusion:{j}/{s}/TP"]["independent"]]]
        org = [[I[f"confusion:{j}/{s}/TN"]["original"], I[f"confusion:{j}/{s}/FP"]["original"]], [I[f"confusion:{j}/{s}/FN"]["original"], I[f"confusion:{j}/{s}/TP"]["original"]]]
        c4 = {I[f"confusion:{j}/{s}/{k}"]["class"] for k in ("TN", "FP", "FN", "TP")}
        a(f"| {LAB[j]} | {s} | {ind} | {org} | {', '.join(sorted(c4))} |")

a("\n## 4. Fold-level comparison\n")
fc2 = Counter((i["class"]) for i in X["items"] if i["section"] == "fold")
a(f"{sum(fc2.values())} fold items: {dict(fc2)}.")
a("- **Compared:** the n per fold and all point metrics for both systems in every judge × fold.")
a("- **NOT_COMPARABLE (15):** fold-level ΔBA bootstrap CIs. Only the original evaluator computed them; the independent review reports fold points only, as its frozen protocol specifies.")
a("- **Unweighted fold means:** " + ", ".join(f"{k} {v}" for k, v in X["by_section"]["unweighted fold mean"].items()) + ".\n")

a("## 5. Context-group sensitivity (736 groups), primary endpoint\n")
a("| Judge | Quantity | Independent | Original | |Δ| | Frozen PASS band | Class |\n|---|---|---:|---:|---:|---:|---|")
for j in J:
    for lab, key in (("ΔBA", f"context-group sensitivity:{j}/delta_ba"), ("CI low", f"context-group sensitivity:{j}/delta_ba_ci/lo"),
                     ("CI high", f"context-group sensitivity:{j}/delta_ba_ci/hi"), ("perm p", f"context-group sensitivity:{j}/perm_p")):
        i = I[key]
        d = i.get("abs_diff")
        a(f"| {LAB[j]} | {lab} | {f6(i['independent']) if lab != 'perm p' else f4(i['independent'])} | "
          f"{f6(i['original']) if lab != 'perm p' else f4(i['original'])} | {'' if d is None else f'{d:.2e}'} | "
          f"{'' if i.get('tolerance_pass') is None else f'{i[chr(116)+chr(111)+chr(108)+chr(101)+chr(114)+chr(97)+chr(110)+chr(99)+chr(101)+chr(95)+chr(112)+chr(97)+chr(115)+chr(115)]:.2e}'} | {i['class']} |")

a("\n## 6. McNemar, transitions, cross-judge summary\n")
mc = Counter(i["class"] for i in X["items"] if i["section"] in ("McNemar", "transitions", "cross-judge (descriptive)"))
a(f"Clustered and exact McNemar (b, c, X², p), correctness transitions, verdict-change counts and the cross-judge mean ΔBA CI: {dict(mc)}.\n")

a("## 7. Differences in definitions, denominators, rounding and procedure\n")
a("| Topic | Independent v1.1 | Original evaluator | Effect observed |\n|---|---|---|---|")
for t in [
    ("Zero-denominator ratios", "NaN; replicates counted (0 occurred)", "0 (`zero_division=0`)", "None: no zero denominator in any pooled, fold or replicate quantity compared"),
    ("Holm rejection rule", "adjusted p ≤ 0.05", "adjusted p < 0.05", "None: no adjusted p equals 0.05"),
    ("Permutation ties", "|Δ*| ≥ |Δobs| − 1e-12", "|Δ*| ≥ |Δobs| − 1e-12", "Same rule. Ties concentrate in the discrete accuracy family (see Gate 1 report)"),
    ("Bootstrap denominators", "resampled row totals", "resampled row totals", "Exact agreement of all 108 query-cluster CI endpoints"),
    ("Query-cluster RNG", "default_rng(42); per fold 0..4 `integers(0,150,(10000,150))`; clusters ordered by (fold, query_key)",
     "identical call sequence and cluster order", "Identical draws, hence exact CI and p agreement. This verifies arithmetic, not independent Monte Carlo error (covered by the seed study)"),
    ("Context-group cluster order", "sorted by (fold, str(context_group_id))", "sorted by (fold, int(context_group_id))",
     "Different cluster-to-draw mapping. 8 Monte Carlo differences, all within the frozen PASS band"),
    ("Percentile CI", "numpy linear interpolation", "numpy linear interpolation", "None"),
    ("Exact McNemar p", "2·BinomCDF(min(b,c))", "`scipy.stats.binomtest`", "Exact agreement"),
    ("Rounding", "full float64 stored", "full float64 stored", "No ROUNDING_ONLY items"),
    ("Scope differences", "Kish n_eff and design effects; B = 100k; 20 seeds", "fold-level ΔBA CIs; language, strata, routing and cost outputs",
     "NOT_COMPARABLE (18); language, strata, routing and cost were outside Gate 2"),
]:
    a("| " + " | ".join(t) + " |")

a("\n## 8. Discrepancy classification summary\n")
a("- **Exact agreement:** " + str(cc.get("EXACT", 0)) + " items. These include every pooled metric, per-class metric, confusion cell, ΔBA, query-cluster CI, "
  "permutation p, Holm p and decision, McNemar result, fold point metric, and the cross-judge CI.")
a("- **Rounding-only:** " + str(cc.get("ROUNDING_ONLY", 0)) + ".")
a("- **Expected methodological difference:** " + str(cc.get("EXPECTED_METHOD", 0)) + ", all in the context-group sensitivity analysis. They come from Monte Carlo draws assigned to differently ordered clusters, and all are within the frozen PASS band.")
a("- **Unexpected discrepancy:** " + str(cc.get("UNEXPECTED", 0)) + ". **Requiring investigation:** " + str(cc.get("INVESTIGATE", 0)) + ".")
a("- **Not comparable or unavailable:** " + str(cc.get("NOT_COMPARABLE", 0)) + ": 15 fold-level CIs (original only) and 3 Kish n_eff values (independent only).")

a("\n## 9. Inputs (SHA-256)\n")
for k, v in X["input_sha256"].items():
    a(f"- `{k}`: `{v}`")
a(f"- comparison script: `{X['script_sha256']}`")
(HERE / "gate2_comparison_report.md").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
print("ok")
