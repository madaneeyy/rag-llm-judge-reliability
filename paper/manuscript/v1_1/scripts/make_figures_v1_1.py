#!/usr/bin/env python
"""Figures for manuscript v1.1 (TMLR). Writes vector PDFs to paper/manuscript/v1_1/latex/figures/.

Changes from v1.0 (make_figures_v1_0.py):
- Latin Modern Sans font, to match the TMLR body/heading fonts (falls back to DejaVu Sans if not found).
- Figure 1: internal identifiers removed (baseline-factuality-v1 -> vanilla prompt; REPLACE_V1 -> replacement),
  route labels no longer overlapped by arrows, left box no longer clipped.
Figures 2-4 are regenerated in the Results batch (data read only from numbers_v1_0.json, never typed by hand).

Usage (repo root):  python paper/manuscript/v1_1/scripts/make_figures_v1_1.py fig1
"""
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

OUT = Path("paper/manuscript/v1_1/latex/figures")
LM = Path.home() / "AppData/Local/Programs/MiKTeX/fonts/opentype/public/lm"
family = "DejaVu Sans"
for f in ("lmsans10-regular.otf", "lmsans10-bold.otf"):
    if (LM / f).exists():
        font_manager.fontManager.addfont(str(LM / f)); family = "Latin Modern Sans"
plt.rcParams.update({"font.family": family, "font.size": 9, "pdf.fonttype": 42, "mathtext.fontset": "cm",
                     "axes.spines.top": False, "axes.spines.right": False})
INK, MUTED, A, B, C, G = "#222222", "#555555", "#2f5d8a", "#c0504d", "#8a8a8a", "#4a7c4a"


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig1():
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    ax.set_xlim(-1.5, 101.5); ax.set_ylim(0, 43); ax.axis("off")

    def box(x, y, w, h, t, fc="#f2f5f9", ec=A):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5,rounding_size=1.4", fc=fc, ec=ec, lw=1))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=7.6, color=INK, linespacing=1.25)

    def arrow(x1, y1, x2, y2, label=None, at=0.5):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1, shrinkA=0, shrinkB=0))
        if label:
            ax.text(x1 + at * (x2 - x1), y1 + at * (y2 - y1), label, ha="center", va="center", fontsize=7, color=MUTED,
                    fontweight="bold", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))

    box(-1, 16, 14.5, 11, "Question,\nfive passages,\nanswer sentence")
    box(18, 30, 21, 9, "Vanilla prompt\n(judge LLM)")
    box(18, 3.5, 21, 12, "NLI features\n(frozen multilingual\nNLI model; 15 statistics)")
    box(44, 3.5, 16, 12, "Router\n(per-fold logistic\nregression; $t_k$)")
    box(72, 30, 14, 9, "NONE:\nvanilla verdict", fc="#f7f7f7", ec=C)
    box(72, 16.5, 14, 9, "ANI specialist\n(same LLM)", fc="#fbefef", ec=B)
    box(72, 3, 14, 9, "CON specialist\n(same LLM)", fc="#fbefef", ec=B)
    box(90.5, 16.5, 10, 9, "Final\nverdict", fc="#eef5ee", ec=G)

    arrow(14, 24.5, 17.5, 33)           # input -> vanilla
    arrow(14, 18.5, 17.5, 10)           # input -> NLI
    arrow(39.5, 9.5, 43.5, 9.5)           # NLI -> router
    arrow(39.5, 34.5, 71.5, 34.5)         # vanilla verdict -> NONE
    arrow(60.5, 13.5, 71.5, 31.5, "NONE", at=0.62)
    arrow(60.5, 10.5, 71.5, 20, "ANI", at=0.62)
    arrow(60.5, 7.5, 71.5, 7.5, "CON", at=0.55)
    arrow(86.5, 33, 93, 26)               # NONE -> final
    arrow(86.5, 21, 90, 21)               # ANI -> final
    arrow(86.5, 8, 93, 16)                # CON -> final
    save(fig, "figure1_fajc_rag_pipeline")


import json
from matplotlib.transforms import blended_transform_factory

N = json.loads(Path("paper/manuscript/submission_candidate_v1_0/supplementary/numbers_v1_0.json").read_text(encoding="utf-8"))
J = [("local_qwen3_8b", "Qwen3-8B"), ("gemini_3_5_flash_lite", "Gemini 3.5 Flash-Lite"), ("groq_gpt_oss_120b", "GPT-OSS-120B")]
STY = [dict(color=A, marker="o", ls="-"), dict(color=B, marker="s", ls="--"), dict(color=C, marker="^", ls=":")]
MINUS = "−"


def sg(x):
    return f"{x:+.3f}".replace("-", MINUS)


def fig2():
    fig, ax = plt.subplots(figsize=(4.3, 1.9))
    tr = blended_transform_factory(ax.transAxes, ax.transData)
    for i, (j, lab) in enumerate(J):
        t = N["judges"][j]["tests"]["balanced_accuracy"]
        d, (lo, hi) = t["observed_delta"], t["ci95"]
        ax.plot([lo, hi], [i, i], color=A, lw=2, solid_capstyle="butt"); ax.plot(d, i, "o", color=A, ms=6)
        ax.text(1.03, i, f"{sg(d)}  [{sg(lo)}, {sg(hi)}]   Holm $p$ = {t['p_holm']:.4f}", transform=tr, va="center", fontsize=8, color=INK)
    ax.axvline(0, color=MUTED, lw=0.8, ls="--")
    ax.set_yticks(range(3)); ax.set_yticklabels([l for _, l in J]); ax.set_ylim(2.5, -0.5)
    ax.set_xlim(-0.08, 0.03); ax.set_xticks([-0.08, -0.06, -0.04, -0.02, 0, 0.02])
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.2f}".replace("-", MINUS)))
    ax.set_xlabel(f"$\\Delta$BA = BA(FAJC-RAG) {MINUS} BA(vanilla)")
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    save(fig, "figure2_delta_balanced_accuracy")


def fig3():
    cats = [("Adds new information", "Adds new information\n(n = 233): miss rate"), ("Contradiction", "Contradiction\n(n = 86): miss rate"),
            ("Direct paraphrase", "Direct paraphrase\n(n = 456)"), ("Logical conclusion", "Logical conclusion\n(n = 404)")]
    fig, axes = plt.subplots(1, 4, figsize=(6.6, 2.4))
    for ax, (c, lab) in zip(axes, cats):
        for (j, jl), st in zip(J, STY):
            s = next(x for x in N["judges"][j]["failure_strata"] if x["category"] == c)
            ax.plot([0, 1], [s["vanilla_p_pred_supported"], s["fajc_p_pred_supported"]], ms=4.5, lw=1.3, label=jl if c == cats[0][0] else None, **st)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Vanilla", "FAJC-RAG"]); ax.set_title(lab, fontsize=8.5); ax.set_xlim(-0.35, 1.35)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("P(predict Supported)")
    fig.legend(loc="lower center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.07)); fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "figure3_category_conditioned_prediction_rates")


def fig4():
    rc = N["routing_confusion"]; cm = rc["rows_human_target_cols_assigned_route"]; L = ["ANI", "CON", "NONE"]
    fig, ax = plt.subplots(figsize=(4.2, 3.1))
    mat = [[cm[t][r] / rc["row_totals"][t] for r in L] for t in L]
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1)
    for a, t in enumerate(L):
        for b, r in enumerate(L):
            ax.text(b, a, f"{cm[t][r]}\n({mat[a][b]:.1%})", ha="center", va="center", fontsize=8.5, color="white" if mat[a][b] > 0.5 else INK)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{r}\n(n = {rc['col_totals'][r]})" for r in L]); ax.set_yticks(range(3))
    ax.set_yticklabels([f"{t} (n = {rc['row_totals'][t]})" for t in L]); ax.set_xlabel("Assigned route"); ax.set_ylabel("Human router target")
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04); cb.set_label("Row proportion", fontsize=8); cb.ax.tick_params(labelsize=8)
    save(fig, "figure4_routing_confusion_matrix")


if __name__ == "__main__":
    which = sys.argv[1:] or ["fig1", "fig2", "fig3", "fig4"]
    for w in which:
        {"fig1": fig1, "fig2": fig2, "fig3": fig3, "fig4": fig4}[w]()
    print("written:", which, "font:", family)
