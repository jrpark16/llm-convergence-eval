"""Build structure-injected (L3) task variants.

Attaches to every pair in tasks_{P0,P1,P2}.jsonl a natural-language
summary of the pair's position in that set's pre-window network. The
measured quantity is the performance change relative to L2 when the
model is handed structure verbally.

Per-class summary : degree, degree percentile, clustering coefficient
Per-pair summary  : common partner count, Adamic-Adar weight,
                    same-section / same-class indicators

Outputs: data/tasks_struct_{P0,P1,P2}.jsonl
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
from paths import IF_SRC, GRAPHS  # noqa: E402
sys.path.insert(0, IF_SRC)
sys.path.insert(0, HERE)

from transfer_v1 import load_domain  # noqa: E402
from gfm_on_tasks import load_p0_graph  # noqa: E402

DATA = os.path.join(ROOT, "data")
SETS = {"P0": None, "P1": "full_cpc_hist_cut2018", "P2": "full_cpc_v2"}


def summarize(g):
    A = g["A"].tocsr()
    deg = np.asarray(A.sum(1)).ravel()
    pct = pd.Series(deg).rank(pct=True).values
    inv_log = 1.0 / np.log(np.maximum(deg, 2))
    # clustering coefficient, computed in blocks
    n = A.shape[0]
    tri = np.zeros(n)
    for s0 in range(0, n, 1000):
        e = min(s0 + 1000, n)
        blk = (A[s0:e] @ A).multiply(A[s0:e])
        tri[s0:e] = np.asarray(blk.sum(1)).ravel() / 2.0
    safe = np.maximum(deg, 1)
    clust = np.where(deg > 1, 2 * tri / (safe * (safe - 1)), 0.0)
    return A, deg, pct, inv_log, clust


def main():
    for name, glabel in SETS.items():
        path = os.path.join(DATA, f"tasks_{name}.jsonl")
        tasks = [json.loads(ln) for ln in open(path, encoding="utf-8")]
        g = load_p0_graph() if name == "P0" else load_domain(GRAPHS,
                                                             glabel)
        idx = g["idx"]
        A, deg, pct, inv_log, clust = summarize(g)
        out = os.path.join(DATA, f"tasks_struct_{name}.jsonl")
        with open(out, "w", encoding="utf-8") as f:
            for t in tasks:
                u, v = idx[t["code_a"]], idx[t["code_b"]]
                nu, nv = A[u].indices, A[v].indices
                common = np.intersect1d(nu, nv)
                aa = float(inv_log[common].sum()) if len(common) else 0.0
                same_sec = t["code_a"][0] == t["code_b"][0]
                same_cls = t["code_a"][:3] == t["code_b"][:3]
                t2 = dict(t)
                t2["struct_a"] = (
                    f"linked to {int(deg[u])} other classes "
                    f"({pct[u]:.0%} degree percentile), clustering "
                    f"{clust[u]:.2f}")
                t2["struct_b"] = (
                    f"linked to {int(deg[v])} other classes "
                    f"({pct[v]:.0%} degree percentile), clustering "
                    f"{clust[v]:.2f}")
                t2["struct_pair"] = (
                    f"{len(common)} common partner classes, "
                    f"Adamic-Adar {aa:.2f}, "
                    f"{'same' if same_sec else 'different'} CPC section, "
                    f"{'same' if same_cls else 'different'} CPC class")
                f.write(json.dumps(t2, ensure_ascii=False) + "\n")
        print(f"{name}: {len(tasks)} struct tasks -> {out}")


if __name__ == "__main__":
    main()
