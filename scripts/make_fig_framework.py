# -*- coding: utf-8 -*-
"""Paper figure 1: the evaluation framework, as a three-band schematic.

a: memorization-gradient timeline around the training cutoff,
b: elicitation ladder, c: dual negative regimes.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patches as mp  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"],
                     "text.color": "#1f2937"})

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")

BLUE, RED, GREY, GREEN, GOLD = ("#2563a8", "#c0394b", "#8a8a8a",
                                "#2f7d5e", "#c98a3d")


def band(ax, fc):
    ax.add_patch(mp.FancyBboxPatch(
        (0.002, 0.01), 0.996, 0.97, boxstyle="round,pad=0.004",
        fc=fc, ec="#c9d4de", lw=0.8, transform=ax.transAxes,
        zorder=-5, clip_on=False))


def arrow(ax, x0, y0, x1, y1, col="#41586e", lw=1.2, style="-|>"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle=style, lw=lw, color=col,
                                mutation_scale=12))


def panel_a(ax):
    ax.set_xlim(0, 30); ax.set_ylim(0, 10); ax.axis("off")
    y = 6.2
    # timeline
    ax.add_patch(mp.Rectangle((1.5, y - 0.5), 12.0, 1.0, fc="#dcebf7",
                              ec="none"))
    ax.add_patch(mp.Rectangle((16.4, y - 0.5), 3.4, 1.0, fc="#fff0d9",
                              ec="none"))
    ax.add_patch(mp.Rectangle((21.6, y - 0.5), 3.0, 1.0, fc="#fbe3e4",
                              ec="none"))
    arrow(ax, 1.0, y, 27.2, y, lw=1.3, style="->")
    for x, lab in [(1.5, "2013"), (13.5, "2018"), (16.4, "2021"),
                   (19.8, "2023"), (21.6, "2024"), (24.6, "2025")]:
        ax.plot([x, x], [y - 0.5, y + 0.5], color="#41586e", lw=0.9)
        ax.text(x, y + 1.1, lab, fontsize=8.2, ha="center")
    # LLM cutoff marker
    ax.plot([20.7, 20.7], [y - 1.7, y + 1.9], color=RED, lw=1.8,
            ls="--")
    ax.text(20.7, y + 2.3, "LLM training-data cutoff (late 2023)",
            fontsize=8.4, ha="center", color=RED, fontweight="bold")
    # set labels
    ax.text(7.5, y - 1.5, "P2: realized 2013-18\nmemorization possible",
            fontsize=8.2, ha="center", color="#1f4e79")
    ax.text(18.1, y - 1.7, "P1: 2021-23\nboundary", fontsize=8.2,
            ha="center", color="#8a6d3b")
    ax.text(23.1, y - 1.7, "P0: 2024-25\nclean prediction",
            fontsize=8.2, ha="center", color="#a94442",
            fontweight="bold")
    ax.text(15.0, 1.0,
            "same task everywhere: score the plausibility that a pair "
            "of CPC classes first combines in the window",
            fontsize=8.0, ha="center", style="italic", color="#555555")


def panel_b(ax):
    ax.set_xlim(0, 30); ax.set_ylim(0, 10); ax.axis("off")
    steps = [
        (2.0, "L1", "ask for a\n0-100 score",
         "score clumping\n(model-dependent)", RED),
        (8.6, "C1", "naive A/B\nforced choice", "position bias\n(collapse)",
         RED),
        (15.2, "C2", "reason, then\nchoose; both orders",
         "bias reduced,\nweak signal", GOLD),
        (21.8, "L2", "rationale, then\nscore", "real signal\n(AUC up to 0.77)",
         GREEN),
    ]
    for x, name, desc, verdict, col in steps:
        ax.add_patch(mp.FancyBboxPatch((x - 1.9, 4.6), 4.3, 3.2,
                                       boxstyle="round,pad=0.12",
                                       fc="white", ec=col, lw=1.4))
        ax.text(x + 0.4, 7.15, name, fontsize=10, ha="center",
                fontweight="bold", color=col)
        ax.text(x + 0.4, 5.75, desc, fontsize=7.6, ha="center")
        ax.text(x + 0.4, 3.1, verdict, fontsize=7.8, ha="center",
                style="italic", color=col)
    for x0 in (4.6, 11.2, 17.8):
        arrow(ax, x0, 6.2, x0 + 1.8, 6.2, lw=1.3)
    ax.add_patch(mp.FancyBboxPatch((26.4, 4.6), 3.2, 3.2,
                                   boxstyle="round,pad=0.12",
                                   fc="#f3f0fa", ec="#6f5b9e", lw=1.2,
                                   linestyle="--"))
    ax.text(28.0, 7.15, "L3", fontsize=10, ha="center",
            fontweight="bold", color="#6f5b9e")
    ax.text(28.0, 5.6, "+ structural\nsummary\ninjected",
            fontsize=7.4, ha="center", color="#6f5b9e")
    ax.text(28.0, 3.1, "injection\nbackfires", fontsize=7.8,
            ha="center", style="italic", color="#6f5b9e")
    arrow(ax, 24.4, 6.2, 26.3, 6.2, lw=1.1, col="#6f5b9e")
    ax.text(15.0, 1.0,
            "identical pairs at every step: differences measure "
            "elicitation, not knowledge",
            fontsize=8.0, ha="center", style="italic", color="#555555")


def panel_c(ax):
    ax.set_xlim(0, 30); ax.set_ylim(0, 10); ax.axis("off")

    def pairviz(cx, du, dv, linked, label, sub, col):
        rng = np.random.default_rng(int(cx * 7))
        for node_x, d in [(cx - 1.4, du), (cx + 1.4, dv)]:
            th = rng.uniform(0, 2 * np.pi, d)
            ax.plot(np.vstack([np.full(d, node_x),
                               node_x + 1.05 * np.cos(th)]),
                    np.vstack([np.full(d, 6.3),
                               6.3 + 0.85 * np.sin(th)]),
                    lw=0.5, color="#b7c4cf", zorder=1)
        ax.scatter([cx - 1.4, cx + 1.4], [6.3, 6.3], s=90,
                   c=[BLUE, GREEN], edgecolors="white", zorder=3)
        ax.plot([cx - 1.4, cx + 1.4], [6.3, 6.3],
                color=col if linked else "#999999",
                ls="-" if linked else ":", lw=2.0 if linked else 1.2,
                zorder=2)
        ax.text(cx, 3.4, label, fontsize=8.6, ha="center",
                fontweight="bold")
        ax.text(cx, 2.1, sub, fontsize=7.6, ha="center",
                color="#555555", style="italic")

    pairviz(5.0, 9, 8, True, "realized pair", "first-time combination",
            RED)
    pairviz(13.5, 2, 1, False, "random negative",
            "low degree betrays it:\nlenient evaluation", GREY)
    pairviz(21.5, 9, 8, False, "degree-matched negative",
            "same degree profile:\nstringent evaluation", GREY)
    ax.text(26.6, 6.3, "every result\nreported under\nboth regimes",
            fontsize=8.0, va="center", color="#333333")


def main():
    fig = plt.figure(figsize=(7.5, 8.4))
    ax_a = fig.add_axes([0.02, 0.675, 0.96, 0.30])
    band(ax_a, "#f4f8fb"); panel_a(ax_a)
    ax_b = fig.add_axes([0.02, 0.345, 0.96, 0.29])
    band(ax_b, "#f6f9f4"); panel_b(ax_b)
    ax_c = fig.add_axes([0.02, 0.015, 0.96, 0.29])
    band(ax_c, "#faf5f2"); panel_c(ax_c)
    fig.text(0.02, 0.975, "a", fontsize=13, fontweight="bold")
    fig.text(0.02, 0.645, "b", fontsize=13, fontweight="bold")
    fig.text(0.02, 0.315, "c", fontsize=13, fontweight="bold")
    fig.savefig(os.path.join(FIG, "fig1_framework.png"), dpi=600,
                bbox_inches="tight")
    print("saved fig1_framework.png")


if __name__ == "__main__":
    main()
