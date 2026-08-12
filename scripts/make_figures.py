# -*- coding: utf-8 -*-
"""Paper figures 2-8 from the analysis outputs.

Design system: Arial, no in-figure titles, panel letters, muted
palette, top/right spines removed, dashed y-grid, 600 dpi.
Inputs: results/matrix_summary.csv, results/baseline_auc.csv,
        results/ollama_*_L2_*.jsonl (fig 7).
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"],
    "font.size": 8.5, "axes.labelsize": 9, "axes.labelcolor": "#1f2937",
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "xtick.color": "#374151", "ytick.color": "#374151",
    "legend.fontsize": 7.5, "axes.linewidth": 0.8,
    "axes.edgecolor": "#4b5563", "text.color": "#1f2937"})

C = {"qwen": "#2563a8", "llama": "#c0394b", "gfm": "#2f7d5e",
     "cn": "#8fbcd4", "aa": "#5b8db0", "spec": "#9aa0a6",
     "gold": "#c98a3d", "noh": "#6f5b9e"}
EB = dict(elinewidth=0.7, capsize=2, capthick=0.7, ecolor="#374151")

mat = pd.read_csv(os.path.join(RES, "matrix_summary.csv"))
base = pd.read_csv(os.path.join(RES, "baseline_auc.csv"))
bp = base.pivot_table(index=["set", "regime"], columns="model",
                      values="AUC")
MOD = {"qwen2.5-7b": ("qwen2.5:7b", C["qwen"]),
       "llama3.1-8b": ("llama3.1:8b", C["llama"])}
SETS = ["P2", "P1", "P0"]
SET_LBL = {"P2": "P2\n2013-18\n(in-corpus)", "P1": "P1\n2021-23\n(boundary)",
           "P0": "P0\n2024-25\n(post-cutoff)"}


def style(ax, ygrid=True):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.5, width=0.7)
    if ygrid:
        ax.grid(axis="y", color="#d1d5db", lw=0.6, ls=(0, (2, 2)),
                alpha=0.8)


def panel(ax, letter, dx=-0.13, dy=1.12):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=12,
            fontweight="bold", va="top", color="#111827")


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=600, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)
    print("saved", name)


# ---------- Fig 2: elicitation ladder ----------
def fig2():
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.1), sharey=True)
    ladder = ["L1", "C1", "C2", "L2"]
    for ax, regime, letter in [(axes[0], "rand", "a"),
                               (axes[1], "deg", "b")]:
        for mkey, (mlab, col) in MOD.items():
            ys = []
            for lev in ladder:
                sub = mat[(mat["model"] == mkey) & (mat["level"] == lev)]
                if lev in ("C1", "C2"):
                    ys.append(sub[f"acc_{regime}"].mean())
                else:  # L1/L2 score levels: AUC
                    v = (sub[f"auc_{regime}"].mean()
                         if len(sub) and f"auc_{regime}" in sub.columns
                         else np.nan)
                    ys.append(v if np.isfinite(v) else 0.5)
            ax.plot(range(4), ys, marker="o", ms=5, lw=1.6, color=col,
                    label=mlab, markeredgecolor="white",
                    markeredgewidth=0.6)
        ax.axhline(0.5, color="#9ca3af", lw=0.9, ls="--")
        ax.text(3.15, 0.492, "chance", fontsize=7, color="#6b7280",
                va="top")
        ax.set_xticks(range(4))
        ax.set_xticklabels(["L1\nscore\nonly", "C1\nnaive\nchoice",
                            "C2\nreasoned\nchoice",
                            "L2\nrationale+\nscore"], fontsize=7.2)
        ax.set_ylim(0.42, 0.85)
        style(ax)
        panel(ax, letter)
    axes[0].set_ylabel("Discrimination (AUC or 2AFC accuracy)")
    axes[0].legend(frameon=False, loc="upper left")
    l1_llama = mat[(mat["model"] == "llama3.1-8b")
                   & (mat["level"] == "L1")]["auc_rand"].mean()
    axes[0].annotate("score clumping\n(4-7 distinct values)",
                     (0.04, (l1_llama if np.isfinite(l1_llama)
                             else 0.5) - 0.008),
                     textcoords="data", xytext=(0.42, 0.452),
                     fontsize=7, color="#6b7280",
                     arrowprops=dict(arrowstyle="->", lw=0.7,
                                     color="#9ca3af"))
    axes[0].annotate("position-bias\ncollapse", (1, 0.52),
                     textcoords="offset points", xytext=(10, 30),
                     fontsize=7, color="#6b7280",
                     arrowprops=dict(arrowstyle="->", lw=0.7,
                                     color="#9ca3af"))
    fig.tight_layout()
    save(fig, "fig2_ladder.png")


# ---------- Fig 3: bias and consistency diagnostics ----------
def fig3():
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.0))
    ax = axes[0]
    x = np.arange(3)
    w = 0.35
    for i, (mkey, (mlab, col)) in enumerate(MOD.items()):
        for j, lev in enumerate(["C1", "C2"]):
            sub = (mat[(mat["model"] == mkey) & (mat["level"] == lev)]
                   .set_index("set").reindex(SETS))
            if lev == "C1":
                ax.bar(x + (i - 0.5) * w, sub["A_rate"], w * 0.45,
                       color=col, alpha=0.45, edgecolor="white",
                       label=f"{mlab} C1")
            else:
                ax.bar(x + (i - 0.5) * w + w * 0.47, sub["A_rate"],
                       w * 0.45, color=col, edgecolor="white",
                       label=f"{mlab} C2")
    ax.axhline(0.5, color="#4b5563", lw=1.0, ls="--")
    ax.text(2.55, 0.515, "unbiased", fontsize=7, color="#4b5563")
    ax.set_xticks(x)
    ax.set_xticklabels(["P2", "P1", "P0"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Option-A selection rate")
    style(ax)
    ax.legend(frameon=False, fontsize=6.3, ncol=2, loc="lower left")
    panel(ax, "a")

    ax = axes[1]
    c2 = mat[mat["level"] == "C2"]
    for i, (mkey, (mlab, col)) in enumerate(MOD.items()):
        sub = c2[c2["model"] == mkey].set_index("set").reindex(SETS)
        ax.bar(x + (i - 0.5) * 0.38, sub["consistency"], 0.34,
               color=col, edgecolor="white", label=mlab)
    ax.axhline(0.5, color="#9ca3af", lw=0.9, ls="--")
    ax.text(2.5, 0.515, "chance", fontsize=7, color="#6b7280")
    ax.set_xticks(x); ax.set_xticklabels(SETS)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Both-order consistency (C2)")
    style(ax)
    ax.legend(frameon=False, fontsize=7)
    panel(ax, "b")
    fig.tight_layout()
    save(fig, "fig3_diagnostics.png")


# ---------- Fig 4: L2 matrix heatmap ----------
def fig4():
    l2 = mat[mat["level"] == "L2"]
    rows = []
    labels = []
    for mkey, (mlab, _) in MOD.items():
        for reg in ("rand", "deg"):
            sub = l2[l2["model"] == mkey].set_index("set").reindex(SETS)
            rows.append(sub[f"auc_{reg}"].values)
            labels.append(f"{mlab} ({reg})")
    for bmod in ("GFM", "CN"):
        for reg in ("rand", "deg"):
            rows.append([bp.loc[(s, reg), bmod] for s in SETS])
            labels.append(f"{bmod} ({reg})")
    M = np.array(rows, dtype=float)
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    im = ax.imshow(M, cmap="RdYlGn", vmin=0.5, vmax=1.0, aspect="auto")
    ax.set_xticks(range(3))
    ax.set_xticklabels([SET_LBL[s] for s in SETS], fontsize=7.5)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=7.5)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center",
                    fontsize=7.5, color="#1f2937")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, shrink=0.75)
    cb.set_label("AUC", fontsize=8)
    cb.outline.set_visible(False)
    fig.tight_layout()
    save(fig, "fig4_heatmap.png")


# ---------- Fig 5: memorization gradient + DiD ----------
def fig5():
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.0),
                             gridspec_kw={"width_ratios": [3, 2]})
    ax = axes[0]
    l2 = mat[mat["level"] == "L2"]
    for mkey, (mlab, col) in MOD.items():
        sub = l2[l2["model"] == mkey].set_index("set").reindex(SETS)
        ax.plot(range(3), sub["auc_deg"], marker="o", ms=5, lw=1.6,
                color=col, label=mlab, markeredgecolor="white",
                markeredgewidth=0.6)
    for bmod, col, mk in [("GFM", C["gfm"], "s"), ("CN", C["cn"], "^")]:
        ax.plot(range(3), [bp.loc[(s, "deg"), bmod] for s in SETS],
                marker=mk, ms=4.5, lw=1.3, ls="--", color=col,
                label=bmod, markeredgecolor="white",
                markeredgewidth=0.5)
    ax.set_xticks(range(3))
    ax.set_xticklabels([SET_LBL[s] for s in SETS], fontsize=7.5)
    ax.set_ylabel("AUC (degree-matched negatives)")
    ax.set_ylim(0.55, 0.85)
    style(ax)
    ax.legend(frameon=False, fontsize=7)
    panel(ax, "a")

    ax = axes[1]
    l2i = l2.set_index(["model", "set"])
    bars, labs, cols = [], [], []
    for mkey, (mlab, col) in MOD.items():
        for reg in ("rand", "deg"):
            llm_drop = (l2i.loc[(mkey, "P2"), f"auc_{reg}"]
                        - l2i.loc[(mkey, "P0"), f"auc_{reg}"])
            gfm_drop = (bp.loc[("P2", reg), "GFM"]
                        - bp.loc[("P0", reg), "GFM"])
            bars.append(llm_drop - gfm_drop)
            labs.append(f"{mlab.split(':')[0]}\n({reg})")
            cols.append(col if reg == "deg" else col + "80")
    ax.bar(range(4), bars, 0.55, color=cols, edgecolor="white")
    ax.axhline(0, color="#4b5563", lw=1.0)
    for i, v in enumerate(bars):
        ax.text(i, v + (0.006 if v >= 0 else -0.013), f"{v:+.3f}",
                ha="center", fontsize=7.2, color="#374151")
    ax.set_xticks(range(4))
    ax.set_xticklabels(labs, fontsize=7)
    ax.set_ylabel("Excess memorization\n(LLM drop minus GFM drop)")
    ax.set_ylim(-0.10, 0.12)
    style(ax)
    panel(ax, "b", dx=-0.24)
    fig.tight_layout()
    save(fig, "fig5_memorization.png")


# ---------- Fig 6: text-structure convergence on P0 ----------
def fig6():
    l2 = mat[mat["level"] == "L2"].set_index(["model", "set"])
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.0), sharey=True)
    order = [("llama3.1:8b", l2.loc[("llama3.1-8b", "P0")], C["llama"]),
             ("qwen2.5:7b", l2.loc[("qwen2.5-7b", "P0")], C["qwen"])]
    for ax, reg, letter in [(axes[0], "deg", "a"), (axes[1], "rand", "b")]:
        names, vals, cols = [], [], []
        for mlab, row, col in order:
            names.append(mlab); vals.append(row[f"auc_{reg}"])
            cols.append(col)
        for bmod, col in [("GFM", C["gfm"]), ("CN", C["cn"]),
                          ("AA", C["aa"])]:
            names.append(bmod); vals.append(bp.loc[("P0", reg), bmod])
            cols.append(col)
        ax.bar(range(5), vals, 0.55, color=cols, edgecolor="white")
        for i, v in enumerate(vals):
            ax.text(i, v + 0.012, f"{v:.3f}", ha="center", fontsize=7.3,
                    color="#374151")
        ax.set_xticks(range(5))
        ax.set_xticklabels(names, fontsize=7, rotation=20)
        ax.set_ylim(0.5, 1.0)
        style(ax)
        panel(ax, letter)
    axes[0].set_ylabel("AUC on P0 (post-cutoff)")
    fig.tight_layout()
    save(fig, "fig6_convergence.png")


# ---------- Fig 7: score distributions ----------
def fig7():
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.0), sharey=True)
    for ax, setp, letter in [(axes[0], "P2", "a"), (axes[1], "P0", "b")]:
        rows = [json.loads(ln) for ln in open(
            os.path.join(RES, f"ollama_qwen2.5-7b_L2_{setp}.jsonl"),
            encoding="utf-8")]
        df = pd.DataFrame(rows)
        df = df[df["error"].isna()].dropna(subset=["score"])
        kinds = ["pos", "neg_deg", "neg_rand"]
        data = [df[df["kind"] == k]["score"].values for k in kinds]
        vp = ax.violinplot(data, positions=range(3), widths=0.7,
                           showmedians=True)
        for i, b in enumerate(vp["bodies"]):
            b.set_facecolor([C["gfm"], C["gold"], C["cn"]][i])
            b.set_alpha(0.6)
        for k in ("cmedians", "cbars", "cmins", "cmaxes"):
            vp[k].set_color("#4b5563")
            vp[k].set_linewidth(0.8)
        ax.set_xticks(range(3))
        ax.set_xticklabels(["realized\n(positive)", "degree-matched\nnegative",
                            "random\nnegative"], fontsize=7.3)
        style(ax)
        panel(ax, letter)
    axes[0].set_ylabel("LLM plausibility score (L2, qwen2.5:7b)")
    fig.tight_layout()
    save(fig, "fig7_scoredist.png")


# ---------- Fig 8: structure injection (L3) effect ----------
def fig8():
    l3 = mat[mat["level"] == "L3"]
    if not len(l3):
        print("fig8 skipped (no L3 rows yet)")
        return
    l2 = mat[mat["level"] == "L2"].set_index(["model", "set"])
    l3i = l3.set_index(["model", "set"])
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.1), sharey=True)
    x = np.arange(3)
    w = 0.19
    for ax, reg, letter in [(axes[0], "deg", "a"), (axes[1], "rand", "b")]:
        for i, (mkey, (mlab, col)) in enumerate(MOD.items()):
            y2 = [l2.loc[(mkey, s), f"auc_{reg}"] for s in SETS]
            y3 = [l3i.loc[(mkey, s), f"auc_{reg}"]
                  if (mkey, s) in l3i.index else np.nan for s in SETS]
            ax.bar(x + (2 * i - 1.5) * w, y2, w * 0.92, color=col,
                   alpha=0.42, edgecolor="white",
                   label=f"{mlab} L2 (text only)")
            ax.bar(x + (2 * i - 0.5) * w, y3, w * 0.92, color=col,
                   edgecolor="white",
                   label=f"{mlab} L3 (+structure)")
            for xi, (v2, v3) in enumerate(zip(y2, y3)):
                if np.isfinite(v3):
                    d = v3 - v2
                    ax.text(x[xi] + (2 * i - 0.5) * w, v3 + 0.012,
                            f"{d:+.2f}", ha="center", fontsize=6.6,
                            color="#374151")
        gfm = [bp.loc[(s, reg), "GFM"] for s in SETS]
        ax.plot(x, gfm, ls="--", lw=1.2, color=C["gfm"], marker="s",
                ms=4, label="GFM (structure only)",
                markeredgecolor="white", markeredgewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels([SET_LBL[s] for s in SETS], fontsize=7.5)
        ax.set_ylim(0.5, 1.0)
        style(ax)
        panel(ax, letter)
    axes[0].set_ylabel("AUC")
    axes[0].legend(frameon=False, fontsize=6.4, loc="upper right")
    fig.tight_layout()
    save(fig, "fig8_structure_injection.png")


if __name__ == "__main__":
    fig2(); fig3(); fig4(); fig5(); fig6(); fig7(); fig8()
