#!/usr/bin/env python
"""Figures for manuscript v1.0. Reads ONLY supplementary/numbers_v1_0.json (extracted from canonical artifacts).
Writes figures/*.png (300 dpi) and figures/*.pdf. Deterministic; no data are computed beyond plotting stored values.
Run from repo root with matplotlib available."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

PKG = Path("paper/manuscript/submission_candidate_v1_0")
N = json.loads((PKG / "supplementary/numbers_v1_0.json").read_text(encoding="utf-8"))
OUT = PKG / "figures"
J = [("local_qwen3_8b", "Qwen3-8B"), ("gemini_3_5_flash_lite", "Gemini 3.5 Flash-Lite"), ("groq_gpt_oss_120b", "GPT-OSS-120B (Groq)")]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
INK, MUTED, A, B, C = "#222222", "#6b6b6b", "#2f5d8a", "#c0504d", "#8a8a8a"


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


# Figure 1: FAJC-RAG pipeline (architecture)
fig, ax = plt.subplots(figsize=(7.2, 3.1)); ax.set_xlim(0, 100); ax.set_ylim(0, 44); ax.axis("off")
def box(x, y, w, h, t, fc="#f2f5f9", ec=A, fs=7.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.5", fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, color=INK)
def arrow(x1, y1, x2, y2, t=None):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1))
    if t: ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 1.2, t, ha="center", fontsize=7, color=MUTED)
box(0, 17, 15, 10, "Question +\n5 passages +\nanswer\nsentence")
box(20, 30, 20, 9, "Vanilla judge call\n(baseline-\nfactuality-v1)")
box(20, 4, 20, 11, "NLI features\nmDeBERTa-v3\n(frozen), 15 stats")
box(45, 4, 15, 11, "Fold-k router\nLR, 3 classes\nthreshold t_k")
box(66, 30, 15, 9, "NONE:\nkeep vanilla", fc="#f7f7f7", ec=C)
box(66, 16, 15, 9, "ANI specialist\n(same judge)", fc="#fbefef", ec=B)
box(66, 3, 15, 9, "CON specialist\n(same judge)", fc="#fbefef", ec=B)
box(86, 16, 14, 9, "Final\nverdict\n(REPLACE_V1)", fc="#eef5ee", ec="#4a7c4a")
arrow(16, 24, 20, 33); arrow(16, 20, 20, 11); arrow(41, 10, 45, 10)
arrow(61, 12, 66, 33, "NONE"); arrow(61, 10, 66, 20, "ANI"); arrow(61, 8, 66, 7, "CON")
arrow(41, 34, 66, 34.5); arrow(81, 34, 90, 25); arrow(81, 20, 86, 20.5); arrow(81, 7, 90, 16)
save(fig, "figure1_fajc_rag_pipeline")

# Figure 2: paired change in balanced accuracy with 95% CI
fig, ax = plt.subplots(figsize=(5.6, 2.2))
for i, (j, lab) in enumerate(J):
    t = N["judges"][j]["tests"]["balanced_accuracy"]
    d, (lo, hi) = t["observed_delta"], t["ci95"]
    ax.plot([lo, hi], [i, i], color=A, lw=2); ax.plot(d, i, "o", color=A, ms=6)
    ax.text(0.03, i, f"ΔBA = {d:+.3f}  [{lo:+.3f}, {hi:+.3f}]   Holm p = {t['p_holm']:.4f}", va="center", fontsize=7.5, color=INK)
ax.axvline(0, color=MUTED, lw=0.8, ls="--"); ax.set_yticks(range(3)); ax.set_yticklabels([l for _, l in J])
ax.set_xlim(-0.08, 0.20); ax.invert_yaxis(); ax.set_xlabel("ΔBA = BA(FAJC-RAG) − BA(vanilla)")
ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
save(fig, "figure2_delta_balanced_accuracy")

# Figure 3: routing confusion matrix (rows: human target; columns: assigned route)
rc = N["routing_confusion"]; cm = rc["rows_human_target_cols_assigned_route"]; L = ["ANI", "CON", "NONE"]
fig, ax = plt.subplots(figsize=(4.4, 3.4))
mat = [[cm[t][r] / rc["row_totals"][t] for r in L] for t in L]
im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1)
for a, t in enumerate(L):
    for b, r in enumerate(L):
        ax.text(b, a, f"{cm[t][r]}\n({mat[a][b]:.1%})", ha="center", va="center", fontsize=8.5, color="white" if mat[a][b] > 0.5 else INK)
ax.set_xticks(range(3)); ax.set_xticklabels([f"{r}\n(n={rc['col_totals'][r]})" for r in L]); ax.set_yticks(range(3))
ax.set_yticklabels([f"{t} (n={rc['row_totals'][t]})" for t in L]); ax.set_xlabel("Assigned route"); ax.set_ylabel("Human router target")
for s in ax.spines.values(): s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04); cb.set_label("Row proportion", fontsize=8)
save(fig, "figure4_routing_confusion_matrix")

# Figure 4: P(predict Supported | human category), vanilla vs FAJC-RAG
cats = [("Adds new information", "ANI (n=233)\nmiss rate"), ("Contradiction", "Contradiction (n=86)\nmiss rate"),
        ("Direct paraphrase", "Direct paraphrase\n(n=456)"), ("Logical conclusion", "Logical conclusion\n(n=404)")]
fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.5), sharey=False)
for ax, (c, lab) in zip(axes, cats):
    for i, (j, jl) in enumerate(J):
        s = next(x for x in N["judges"][j]["failure_strata"] if x["category"] == c)
        ax.plot([0, 1], [s["vanilla_p_pred_supported"], s["fajc_p_pred_supported"]], "-o", color=[A, B, C][i], ms=4, lw=1.2,
                label=jl if c == cats[0][0] else None)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Vanilla", "FAJC"]); ax.set_title(lab, fontsize=8); ax.set_xlim(-0.3, 1.3)
axes[0].set_ylabel("P(predict Supported)")
fig.legend(loc="lower center", ncol=3, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, -0.08)); fig.tight_layout()
save(fig, "figure3_category_conditioned_prediction_rates")
print("figures written")
