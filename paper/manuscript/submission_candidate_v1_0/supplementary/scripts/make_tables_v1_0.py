#!/usr/bin/env python
"""Result tables for manuscript v1.0, generated ONLY from supplementary/numbers_v1_0.json. Writes tables/*.md."""
import json
from pathlib import Path

PKG = Path("paper/manuscript/submission_candidate_v1_0")
N = json.loads((PKG / "supplementary/numbers_v1_0.json").read_text(encoding="utf-8"))
T = PKG / "tables"
J = [("local_qwen3_8b", "Qwen3-8B"), ("gemini_3_5_flash_lite", "Gemini 3.5 Flash-Lite"), ("groq_gpt_oss_120b", "GPT-OSS-120B (Groq)")]
f3 = lambda x: f"{x:.3f}"
s3 = lambda x: f"{x:+.3f}".replace("-", "−")
ci = lambda c: f"[{s3(c[0])}, {s3(c[1])}]"
p4 = lambda p: f"{p:.4f}"


def write(name, lines):
    (T / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


# Table 3: primary endpoint
L = ["| Judge | BA vanilla | BA FAJC-RAG | ΔBA [95% CI] | Permutation p | Holm-adjusted p |", "|---|---:|---:|---|---:|---:|"]
for j, lab in J:
    v, t = N["judges"][j], N["judges"][j]["tests"]["balanced_accuracy"]
    L.append(f"| {lab} | {f3(v['vanilla']['balanced_accuracy'])} | {f3(v['fajc']['balanced_accuracy'])} | {s3(t['observed_delta'])} {ci(t['ci95'])} | {p4(t['p_raw'])} | {p4(t['p_holm'])} |")
write("table3_primary_endpoint.md", L)

# Table 4: secondary endpoints (each its own Holm family of 3)
L = ["| Judge | Metric | Vanilla | FAJC-RAG | Δ [95% CI] | Holm-adjusted p |", "|---|---|---:|---:|---|---:|"]
for j, lab in J:
    for m, ml in (("cohen_kappa", "Cohen's κ"), ("accuracy", "Accuracy"), ("macro_f1", "Macro-F1")):
        v, t = N["judges"][j], N["judges"][j]["tests"][m]
        L.append(f"| {lab} | {ml} | {f3(v['vanilla'][m])} | {f3(v['fajc'][m])} | {s3(t['observed_delta'])} {ci(t['ci95'])} | {p4(t['p_holm'])} |")
write("table4_secondary_endpoints.md", L)

# Table 5: class recalls and verdict transitions (descriptive)
L = ["| Judge | NS recall vanilla → FAJC | S recall vanilla → FAJC | Verdicts changed | NS→S | S→NS | Became correct | Became incorrect |",
     "|---|---|---|---:|---:|---:|---:|---:|"]
for j, lab in J:
    v = N["judges"][j]; tr = v["transitions"]
    L.append(f"| {lab} | {f3(v['vanilla']['not_supported_recall'])} → {f3(v['fajc']['not_supported_recall'])} | "
             f"{f3(v['vanilla']['supported_recall'])} → {f3(v['fajc']['supported_recall'])} | {tr['n'] - tr['verdict_unchanged']} | "
             f"{tr['changed_not_supported_to_supported']} | {tr['changed_supported_to_not_supported']} | {tr['incorrect_to_correct']} | {tr['correct_to_incorrect']} |")
write("table5_recalls_and_transitions.md", L)

# Table 6: routing confusion matrix
rc = N["routing_confusion"]; cm = rc["rows_human_target_cols_assigned_route"]; R = ["ANI", "CON", "NONE"]
L = ["| Human router target ↓ / Assigned route → | ANI | CON | NONE | Row total | Router recall |", "|---|---:|---:|---:|---:|---:|"]
for t in R:
    L.append(f"| {t} | " + " | ".join(str(cm[t][r]) for r in R) + f" | {rc['row_totals'][t]} | {cm[t][t]}/{rc['row_totals'][t]} = {rc['router_recall'][t]:.3f} |")
L.append("| Column total | " + " | ".join(str(rc["col_totals"][r]) for r in R) + f" | {rc['n']} | |")
L.append("| Route precision | " + " | ".join(f"{cm[r][r]}/{rc['col_totals'][r]} = {rc['route_precision'][r]:.3f}" for r in R) + " | | |")
write("table7_routing_confusion_matrix.md", L)

# Table 7: category-conditioned prediction rates
L = ["| Judge | Human category (n) | Role | P(Supported) vanilla | P(Supported) FAJC-RAG | Δ [95% CI] |", "|---|---|---|---:|---:|---|"]
for j, lab in J:
    for c in ("Adds new information", "Contradiction", "Direct paraphrase", "Logical conclusion"):
        s = next(x for x in N["judges"][j]["failure_strata"] if x["category"] == c)
        role = "miss rate (lower is better)" if s["role"] == "primary_failure" else "1 − false rejection (higher is better)"
        L.append(f"| {lab} | {c} ({s['n']}) | {role} | {f3(s['vanilla_p_pred_supported'])} | {f3(s['fajc_p_pred_supported'])} | {s3(s['delta_p_pred_supported'])} {ci(s['delta_ci95'])} |")
write("table6_category_conditioned_rates.md", L)

# Table 8: route-conditioned recalls (descriptive, selection-affected)
L = ["| Judge | Route (n) | Gold NS share | NS recall vanilla → FAJC | S recall vanilla → FAJC | Net corrected |", "|---|---|---:|---|---|---:|"]
for j, lab in J:
    for r in ("ANI", "CON"):
        x = N["judges"][j]["routes"][r]
        L.append(f"| {lab} | {r} ({x['n']}) | {x['gold_not_supported_share']:.3f} | {f3(x['vanilla_not_supported_recall'])} → {f3(x['fajc_not_supported_recall'])} | "
                 f"{f3(x['vanilla_supported_recall'])} → {f3(x['fajc_supported_recall'])} | {x['transitions']['net_corrected']:+d} |".replace("| -", "| −"))
write("table8_route_conditioned_recalls.md", L)

# Table 9: calls, latency and tokens
L = ["| Judge | Vanilla calls | Specialist calls | Additional calls as executed | Vanilla mean latency (s) | Specialist mean latency (s) | Specialist total tokens |", "|---|---:|---:|---:|---:|---:|---:|"]
for j, lab in J:
    c = N["judges"][j]["cost"]; lc = c["llm_calls"]
    tok = c["specialist_total_tokens"]["total"]
    L.append(f"| {lab} | {lc['vanilla']} | {lc['additional_calls_as_executed']} | {lc['additional_call_ratio_as_executed']:.1%} | "
             f"{c['vanilla_latency_mean_s']:.2f} | {c['specialist_latency_mean_s']:.2f} | {'not recorded' if tok is None else f'{int(tok):,}'} |")
write("table9_calls_latency_tokens.md", L)

# Supplementary: folds and languages
L = ["| Judge | Stratum | n | BA vanilla | BA FAJC-RAG | ΔBA |", "|---|---|---:|---:|---:|---:|"]
for j, lab in J:
    for f in N["judges"][j]["folds"]:
        L.append(f"| {lab} | fold {f['outer_fold']} | {f['n']} | {f3(f['vanilla_balanced_accuracy'])} | {f3(f['fajc_balanced_accuracy'])} | {s3(f['fajc_balanced_accuracy'] - f['vanilla_balanced_accuracy'])} |")
    for f in N["judges"][j]["languages"]:
        L.append(f"| {lab} | {f['language']} | {f['n']} | {f3(f['vanilla_balanced_accuracy'])} | {f3(f['fajc_balanced_accuracy'])} | {s3(f['fajc_balanced_accuracy'] - f['vanilla_balanced_accuracy'])} |")
write("tableS1_folds_and_languages.md", L)

# Supplementary: sensitivity and accuracy tests
L = ["| Judge | ΔBA, context-group clusters (736) [95% CI] | Permutation p (context groups) | Clustered McNemar χ² (query) | p | Discordant b / c |", "|---|---|---:|---:|---:|---|"]
for j, lab in J:
    v = N["judges"][j]; cg = v["context_group_sensitivity"]; m = v["mcnemar"]
    L.append(f"| {lab} | {s3(cg['delta_balanced_accuracy'])} {ci(cg['delta_balanced_accuracy_ci95'])} | {p4(cg['permutation_p_two_sided'])} | "
             f"{m['clustered_mcnemar_durkalski_2003']['chi2_df1']:.3f} | {p4(m['clustered_mcnemar_durkalski_2003']['p_value'])} | "
             f"{m['discordant_vanilla_correct_fajc_wrong']} / {m['discordant_vanilla_wrong_fajc_correct']} |")
write("tableS2_sensitivity_and_mcnemar.md", L)
print("tables written")
