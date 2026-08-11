"""Structural baselines (GFM, CN, AA) on the identical task pairs.

Scores every pair in the evaluation sets with the identity-free
GraphSAGE model (3 seeds, trained on the set's pre-window graph) and
with the common-neighbours and Adamic-Adar heuristics, so that every
comparison with the LLMs is on exactly the same pairs.

Outputs: results/baselines_{P0,P1,P2}.csv (per-pair scores),
         results/baseline_auc.csv
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
from paths import IF_SRC, GRAPHS  # noqa: E402
sys.path.insert(0, IF_SRC)

from transfer_v1 import (  # noqa: E402
    load_domain, train_domain, structural_features, _norm_adj)
from sklearn.metrics import roc_auc_score  # noqa: E402

DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")
SEEDS = [42, 43, 44]
SETS = {"P0": "full_cpc_hist25", "P1": "full_cpc_hist_cut2018",
        "P2": "full_cpc_v2"}
P0_CUT = 2023


def load_p0_graph():
    """P0: build the <=2023 training graph from the hist25 edges."""
    import scipy.sparse as sp
    edges = pd.read_csv(os.path.join(GRAPHS, "full_cpc_hist25",
                                     "edges_yearly.csv"))
    train = (edges[edges["year"] <= P0_CUT]
             .groupby(["src", "dst"], as_index=False)["weight"].sum())
    nodes = sorted(set(train["src"]) | set(train["dst"]))
    idx = {n: i for i, n in enumerate(nodes)}
    r = train["src"].map(idx).values
    c = train["dst"].map(idx).values
    n = len(nodes)
    A = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
    A = ((A + A.T) > 0).astype(np.float32).tocsr()
    z = np.zeros((0, 2), dtype=int)
    return {"label": "p0", "A": A, "n": n, "idx": idx, "_cache": {},
            "val_pos": z, "val_neg": z, "test_pos": z, "test_neg": z}


def main():
    os.makedirs(RES, exist_ok=True)
    auc_rows = []
    for name, glabel in SETS.items():
        tpath = os.path.join(DATA, f"tasks_{name}.jsonl")
        if not os.path.exists(tpath):
            print(f"skip {name} (no tasks)")
            continue
        tasks = [json.loads(ln) for ln in open(tpath, encoding="utf-8")]
        g = (load_p0_graph() if name == "P0"
             else load_domain(GRAPHS, glabel))
        idx = g["idx"]
        pairs = np.array([[idx[t["code_a"]], idx[t["code_b"]]]
                          for t in tasks])
        y = np.array([1 if t["kind"] == "pos" else 0 for t in tasks])
        kinds = np.array([t["kind"] for t in tasks])

        A = g["A"].tocsr()
        deg = np.asarray(A.sum(1)).ravel()
        inv_log = 1.0 / np.log(np.maximum(deg, 2))
        cn, aa = [], []
        for u, v in pairs:
            common = np.intersect1d(A[u].indices, A[v].indices)
            cn.append(len(common))
            aa.append(inv_log[common].sum() if len(common) else 0.0)
        df = pd.DataFrame({"code_a": [t["code_a"] for t in tasks],
                           "code_b": [t["code_b"] for t in tasks],
                           "kind": kinds, "y": y,
                           "CN": cn, "AA": aa})

        x = torch.tensor(structural_features(A))
        P = _norm_adj(A)
        for seed in SEEDS:
            m = train_domain(g, epochs=300, seed=seed)
            with torch.no_grad():
                h = m.encode(x, P)
                s = m.score(h, torch.tensor(pairs,
                                            dtype=torch.long)).numpy()
            df[f"GFM_s{seed}"] = s
        df["GFM"] = df[[f"GFM_s{s}" for s in SEEDS]].mean(axis=1)
        df.to_csv(os.path.join(RES, f"baselines_{name}.csv"),
                  index=False, encoding="utf-8-sig")

        for regime, mask in [("rand", kinds != "neg_deg"),
                             ("deg", kinds != "neg_rand")]:
            sub = df[mask]
            for col in ["GFM", "CN", "AA"]:
                auc_rows.append({
                    "set": name, "regime": regime, "model": col,
                    "AUC": roc_auc_score(sub["y"], sub[col])})
        print(f"{name} done ({len(df)} pairs)")

    out = pd.DataFrame(auc_rows)
    out.to_csv(os.path.join(RES, "baseline_auc.csv"), index=False,
               encoding="utf-8-sig")
    print(out.pivot_table(index=["set", "regime"], columns="model",
                          values="AUC").round(4).to_string())


if __name__ == "__main__":
    main()
