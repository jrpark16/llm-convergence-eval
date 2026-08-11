"""Full-matrix analysis.

2 models x 3 sets x 5 protocols: C1/C2 accuracy with position-bias
and consistency diagnostics, L1/L2/L3 AUC under both negative
regimes with distributional diagnostics, structural baselines, and
the memorization difference-in-differences (each model's P2-to-P0
drop minus the graph baseline's drop).

Outputs: results/matrix_summary.csv, results/analysis_report.txt
"""

from __future__ import annotations

import glob
import json
import os

import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")


def load(fname):
    rows = [json.loads(ln) for ln in
            open(os.path.join(RES, fname), encoding="utf-8")]
    df = pd.DataFrame(rows)
    return df[df["error"].isna()]


def main():
    out_rows = []
    report = []

    # ---- C1/C2 (forced choice) ----
    for f in sorted(glob.glob(os.path.join(RES, "ollama_*_C?_*.jsonl"))):
        base = os.path.basename(f)
        _, model, level, setp = base.replace(".jsonl", "").split("_")
        df = load(base).drop_duplicates(subset=["qid"])
        df = df.dropna(subset=["choice"])
        arate = (df["choice"] == "A").mean()
        row = {"model": model, "level": level, "set": setp,
               "A_rate": round(arate, 3)}
        for nk in ("neg_deg", "neg_rand"):
            sub = df[df["neg_kind"] == nk]
            row[f"acc_{nk[4:]}"] = round(sub["correct"].mean(), 4)
        if level == "C2" and "pair_id" in df.columns:
            piv = df.pivot_table(index=["pair_id", "neg_kind"],
                                 columns=df["qid"].str[-1],
                                 values="correct", aggfunc="first")
            piv = piv.dropna()
            if len(piv):
                row["consistency"] = round((piv["f"] == piv["m"]).mean(), 3)
                row["both_correct"] = round(
                    ((piv["f"] == 1) & (piv["m"] == 1)).mean(), 3)
        out_rows.append(row)

    # ---- L1/L2/L3 (scores) ----
    for f in sorted(glob.glob(os.path.join(RES, "ollama_*_L?_*.jsonl"))):
        base = os.path.basename(f)
        _, model, level, setp = base.replace(".jsonl", "").split("_")
        df = load(base).dropna(subset=["score"])
        df = df.drop_duplicates(subset=["code_a", "code_b", "kind"])
        if not len(df):
            continue
        row = {"model": model, "level": level, "set": setp,
               "n": len(df), "score_std": round(df["score"].std(), 1),
               "n_unique_scores": df["score"].nunique()}
        for reg, kinds in [("rand", ["pos", "neg_rand"]),
                           ("deg", ["pos", "neg_deg"])]:
            sub = df[df["kind"].isin(kinds)]
            y = (sub["kind"] == "pos").astype(int)
            if y.nunique() == 2:
                row[f"auc_{reg}"] = round(
                    roc_auc_score(y, sub["score"]), 4)
        out_rows.append(row)

    mat = pd.DataFrame(out_rows)
    mat.to_csv(os.path.join(RES, "matrix_summary.csv"), index=False,
               encoding="utf-8-sig")

    # ---- baselines + difference-in-differences ----
    base_auc = pd.read_csv(os.path.join(RES, "baseline_auc.csv"))
    bp = base_auc.pivot_table(index=["set", "regime"], columns="model",
                              values="AUC")
    report.append("=== baselines (identical pairs) ===")
    report.append(bp.round(4).to_string())

    l2 = mat[mat["level"] == "L2"].set_index(["model", "set"])
    score_levels = mat[mat["level"].isin(["L1", "L2", "L3"])]
    report.append("\n=== L1/L2/L3 AUC matrix ===")
    report.append(score_levels.to_string(index=False))
    report.append("\n=== C1/C2 accuracy matrix ===")
    report.append(mat[mat["level"].isin(["C1", "C2"])]
                  .to_string(index=False))

    report.append("\n=== memorization DiD (P2->P0 drop minus GFM drop) ===")
    for model in l2.index.get_level_values(0).unique():
        for reg in ("rand", "deg"):
            try:
                llm_drop = (l2.loc[(model, "P2"), f"auc_{reg}"]
                            - l2.loc[(model, "P0"), f"auc_{reg}"])
                gfm_drop = (bp.loc[("P2", reg), "GFM"]
                            - bp.loc[("P0", reg), "GFM"])
                report.append(
                    f"{model} {reg}: LLM drop {llm_drop:+.4f}, "
                    f"GFM drop {gfm_drop:+.4f}, DiD(excess memorization) "
                    f"{llm_drop - gfm_drop:+.4f}")
            except KeyError:
                pass

    txt = "\n".join(report)
    open(os.path.join(RES, "analysis_report.txt"), "w",
         encoding="utf-8").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
