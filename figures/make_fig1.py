#!/usr/bin/env python3
"""Four-stage audit pipeline figure, authored at cas-dc column width.

Works in inches throughout (axes limits equal the figure size), and sizes each
box from its own line count, so nothing overflows and the figure height is
whatever the content needs.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

W = 3.40                               # cas-dc single-column width, inches
TITLE_FS, SUB_FS, BODY_FS = 7.2, 5.9, 5.75
PT = 1 / 72

MARGIN = 0.03
ARROW = 0.10
PAD_TOP, PAD_BOT = 0.058, 0.050
TITLE_H, SUB_H = 0.098, 0.080
LINE_H = 0.078

DET_FACE, DET_EDGE = "#ffffff", "#2b2b2b"
LLM_FACE, LLM_EDGE = "#d9d9d9", "#000000"

STAGES = [
    ("Stage 1   Schema Profiler", "deterministic", [
        "Bounded sample, union-joined across shards. Per column:",
        "dtype, cardinality, missing rate, normalised mutual",
        "information, heuristic flags. Proposes duplicate pairs."], False),
    ("Stage 2   LLM Semantic Auditor", "qwen2.5:14b, local, temperature 0", [
        "Triaged columns only, each classified label_derived /",
        "identifier / timestamp / legitimate with a rationale.",
        "The output is a proposal, never a decision."], True),
    ("Stage 3   Empirical Verifier", "deterministic", [
        "Single-column decision-tree probe scored by MCC:",
        "label-determining above 0.95, suspicious above 0.70.",
        "Structural and name evidence can override or propose."], False),
    ("Stage 4   Duplicate Confirmation", "deterministic, full data", [
        "Each proposed pair re-checked on the complete column.",
        "Exact match confirms; numeric columns fall back to a",
        "relative-tolerance comparison."], False),
]

OUT_TITLE = "Verified DROP_COLS / CAT_COLS"
OUT_SUB = "into the knowledge base"


def box_height(nlines: int) -> float:
    return PAD_TOP + TITLE_H + SUB_H + nlines * LINE_H + PAD_BOT


def main() -> None:
    heights = [box_height(len(b)) for _, _, b, _ in STAGES]
    out_h = PAD_TOP + TITLE_H + SUB_H + PAD_BOT * 0.8
    H = (MARGIN * 2 + sum(heights) + out_h + ARROW * len(STAGES))

    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    ax.invert_yaxis()

    x0, bw = MARGIN, W - 2 * MARGIN
    y = MARGIN

    def arrow(y_from: float, y_to: float) -> None:
        ax.add_patch(FancyArrowPatch(
            (W / 2, y_from), (W / 2, y_to), arrowstyle="-|>",
            mutation_scale=7.5, linewidth=0.95, color="#2b2b2b",
            shrinkA=0, shrinkB=0, zorder=1))

    for i, ((title, sub, body, is_llm), bh) in enumerate(zip(STAGES, heights)):
        ax.add_patch(FancyBboxPatch(
            (x0, y), bw, bh,
            boxstyle="round,pad=0,rounding_size=0.05",
            linewidth=1.25 if is_llm else 1.0,
            linestyle="solid" if not is_llm else (0, (3.0, 1.7)),
            facecolor=LLM_FACE if is_llm else DET_FACE,
            edgecolor=LLM_EDGE if is_llm else DET_EDGE, zorder=2))
        ty = y + PAD_TOP + TITLE_H * 0.5
        ax.text(W / 2, ty, title, ha="center", va="center",
                fontsize=TITLE_FS, fontweight="bold", zorder=3)
        ax.text(W / 2, ty + TITLE_H * 0.5 + SUB_H * 0.5, sub,
                ha="center", va="center", fontsize=SUB_FS,
                style="italic", color="#4a4a4a", zorder=3)
        by = y + PAD_TOP + TITLE_H + SUB_H
        for k, line in enumerate(body):
            ax.text(W / 2, by + (k + 0.5) * LINE_H, line, ha="center",
                    va="center", fontsize=BODY_FS, zorder=3)
        y += bh
        arrow(y, y + ARROW)
        y += ARROW

    ax.add_patch(FancyBboxPatch(
        (x0, y), bw, out_h,
        boxstyle="round,pad=0,rounding_size=0.05",
        linewidth=1.3, facecolor="#efefef", edgecolor="#000000", zorder=2))
    ax.text(W / 2, y + PAD_TOP + TITLE_H * 0.5, OUT_TITLE, ha="center",
            va="center", fontsize=TITLE_FS, fontweight="bold",
            family="monospace", zorder=3)
    ax.text(W / 2, y + PAD_TOP + TITLE_H + SUB_H * 0.5, OUT_SUB,
            ha="center", va="center", fontsize=SUB_FS, style="italic",
            color="#4a4a4a", zorder=3)

    out = "/mnt/user-data/outputs/manuscript/figs/fig1_agent_pipeline.pdf"
    fig.savefig(out, format="pdf")
    fig.savefig(out.replace(".pdf", ".png"), format="png", dpi=400)
    plt.close(fig)
    print(f"wrote {out}  ({W:.2f} x {H:.2f} in)")


if __name__ == "__main__":
    main()
