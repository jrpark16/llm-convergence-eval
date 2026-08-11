"""Build the P0 evaluation set: post-cutoff first-time pairs.

P0 contains class pairs first realized in 2024-2025, strictly after
the documented training cutoffs (late 2023) of the evaluated models,
so no model output can be recall of the realized event.

- Rebuilds the historical graph extended through 2025
  (full_cpc_hist25) if needed.
- Positives: absent up to 2023, cumulative support >= 2 in 2024-25
  (the lower threshold reflects the shorter window and grant lag).
- Negatives: degree-matched and random, drawn on the <=2023 graph.

Outputs: data/tasks_P0.jsonl, <TCG>/output/graphs/full_cpc_hist25/
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
from paths import TECH, IF_SRC, GRAPHS  # noqa: E402
sys.path.insert(0, IF_SRC)
sys.path.insert(0, os.path.join(TECH, "scripts"))
sys.path.insert(0, HERE)

from hardtask_v1 import sample_negatives  # noqa: E402
from build_llm_tasks import load_titles, title_of  # noqa: E402

DATA = os.path.join(ROOT, "data")
N_PER = 300
SEED = 42
CUT = 2023
MIN_SUPPORT = 2


def ensure_hist25():
    """Extraction and graph through 2025; rebuild if the existing
    output does not include 2024+."""
    import build_full_cpc_graph as B
    B.YEAR_MAX = 2025
    cpc25 = os.path.join(TECH, "data", "cpc_hist25.csv")
    if not os.path.exists(cpc25):
        import extract_cpc_hist as E
        E.OUT = cpc25
        E.main()
    out = os.path.join(GRAPHS, "full_cpc_hist25")
    edges_path = os.path.join(out, "edges_yearly.csv")
    stale = True
    if os.path.exists(edges_path):
        import pandas as _pd
        ymax = _pd.read_csv(edges_path, usecols=["year"])["year"].max()
        stale = ymax < 2024
    if stale:
        B.main(cpc_path=cpc25, out_dir=out)
    return out


def main():
    os.makedirs(DATA, exist_ok=True)
    gdir = ensure_hist25()
    edges = pd.read_csv(os.path.join(gdir, "edges_yearly.csv"))
    print(f"hist25 edges: {len(edges):,}, years "
          f"{edges['year'].min()}-{edges['year'].max()}")

    train = (edges[edges["year"] <= CUT]
             .groupby(["src", "dst"], as_index=False)["weight"].sum())
    train_pairs = set(zip(train["src"], train["dst"]))
    train_nodes = sorted(set(train["src"]) | set(train["dst"]))
    idx = {n: i for i, n in enumerate(train_nodes)}

    fut = (edges[edges["year"] > CUT]
           .groupby(["src", "dst"], as_index=False)["weight"].sum())
    fut = fut[fut["weight"] >= MIN_SUPPORT]
    pairs_s = pd.Series(list(zip(fut["src"], fut["dst"])), index=fut.index)
    fut = fut[~pairs_s.isin(train_pairs)]
    fut = fut[fut["src"].isin(idx) & fut["dst"].isin(idx)]
    print(f"P0 positives available: {len(fut):,}")

    import scipy.sparse as sp
    r = train["src"].map(idx).values
    c = train["dst"].map(idx).values
    n = len(train_nodes)
    A = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
    A = ((A + A.T) > 0).astype(np.float32).tocsr()

    pos_idx = np.c_[fut["src"].map(idx).values, fut["dst"].map(idx).values]
    known = set(map(tuple, np.sort(pos_idx, axis=1))) | \
        set(map(tuple, np.sort(np.c_[r, c], axis=1)))
    rng = np.random.default_rng(SEED)
    neg_deg = sample_negatives(A, pos_idx, "degmatch", known, seed=SEED)

    neg_rand = []
    while len(neg_rand) < len(pos_idx):
        a, b = rng.integers(0, n, 2)
        p = (min(a, b), max(a, b))
        if a != b and p not in known:
            neg_rand.append(p)
    neg_rand = np.array(neg_rand)

    main_t, sub_t = load_titles()
    inv = {i: nname for nname, i in idx.items()}

    def render(arr, k):
        out = []
        for i in rng.permutation(len(arr)):
            a, b = inv[arr[i][0]], inv[arr[i][1]]
            ta, tb = title_of(a, main_t, sub_t), title_of(b, main_t, sub_t)
            if ta and tb:
                out.append({"code_a": a, "title_a": ta,
                            "code_b": b, "title_b": tb})
            if len(out) >= k:
                break
        return out

    k = min(N_PER, len(pos_idx))
    sets = {"pos": render(pos_idx, k), "neg_deg": render(neg_deg, k),
            "neg_rand": render(neg_rand, k)}
    path = os.path.join(DATA, "tasks_P0.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for kind, arr in sets.items():
            for p in arr:
                f.write(json.dumps({"set": "P0", "window": "2024-2025",
                                    "kind": kind, **p},
                                   ensure_ascii=False) + "\n")
    print(f"P0: {sum(len(v) for v in sets.values())} pairs -> {path}")


if __name__ == "__main__":
    main()
