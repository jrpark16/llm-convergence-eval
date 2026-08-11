"""Build two-alternative forced-choice (2AFC) questions.

A design immune to constant-score collapse: a realized positive pair
and a negative pair are shown side by side and the model is asked
which is more plausible. 2AFC accuracy is a direct estimator of AUC.
The presentation order is randomized (seeded), and every question is
also emitted with the options swapped, enabling position-bias and
both-order-consistency diagnostics.

Inputs : data/tasks_{P0,P1,P2}.jsonl
Outputs: data/pairwise_{P0,P1,P2}.jsonl
         (one line = one question: pos vs neg_deg or pos vs neg_rand)
"""

from __future__ import annotations

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
SEED = 42


def main():
    rng = np.random.default_rng(SEED)
    for name in ("P0", "P1", "P2"):
        path = os.path.join(DATA, f"tasks_{name}.jsonl")
        if not os.path.exists(path):
            print(f"skip {name} (no task file)")
            continue
        tasks = [json.loads(ln) for ln in open(path, encoding="utf-8")]
        by = {}
        for t in tasks:
            by.setdefault(t["kind"], []).append(t)
        out = os.path.join(DATA, f"pairwise_{name}.jsonl")
        n_q = 0
        with open(out, "w", encoding="utf-8") as f:
            for neg_kind in ("neg_deg", "neg_rand"):
                negs = by.get(neg_kind, [])
                poss = by.get("pos", [])
                k = min(len(negs), len(poss))
                for i in range(k):
                    p, ng = poss[i], negs[i]
                    pos_first = bool(rng.integers(0, 2))
                    # both presentation orders (consistency diagnostic)
                    for suffix, pf in (("f", pos_first), ("m", not pos_first)):
                        a, b = (p, ng) if pf else (ng, p)
                        f.write(json.dumps({
                            "set": name, "window": p["window"],
                            "neg_kind": neg_kind,
                            "qid": f"{neg_kind}_{i}_{suffix}",
                            "pair_id": f"{neg_kind}_{i}",
                            "pos_position": "A" if pf else "B",
                            "a_code_1": a["code_a"],
                            "a_title_1": a["title_a"],
                            "a_code_2": a["code_b"],
                            "a_title_2": a["title_b"],
                            "b_code_1": b["code_a"],
                            "b_title_1": b["title_a"],
                            "b_code_2": b["code_b"],
                            "b_title_2": b["title_b"],
                        }, ensure_ascii=False) + "\n")
                        n_q += 1
        print(f"{name}: {n_q} forced-choice questions -> {out}")


if __name__ == "__main__":
    main()
