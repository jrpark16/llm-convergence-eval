"""Build the P1 and P2 evaluation task sets.

P1 (realized 2021-2023, network observed to 2018) brackets the
training cutoffs of the evaluated models; P2 (realized 2013-2018,
network observed to 2012) lies fully inside modern training corpora.
Each set contains 300 positives, 300 degree-matched negatives and 300
random negatives (seed 42), rendered as CPC main-group codes plus
official titles.

Inputs : graphs built by tech-convergence-grammar,
         data/CPCTitleList.zip (official CPC title list)
Outputs: data/tasks_{P1,P2}.jsonl, data/cpc_titles.csv
"""

from __future__ import annotations

import json
import os
import re
import sys
import zipfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
from paths import TECH, IF_SRC, GRAPHS  # noqa: E402
sys.path.insert(0, IF_SRC)
sys.path.insert(0, os.path.join(TECH, "scripts"))

from transfer_v1 import load_domain  # noqa: E402
from e1_round3 import degmatch_negs  # noqa: E402

DATA = os.path.join(ROOT, "data")
N_PER = 300
SEED = 42


def load_titles() -> tuple:
    """CPC titles: main-group level first, subclass fallback."""
    z = zipfile.ZipFile(os.path.join(DATA, "CPCTitleList.zip"))
    main, sub = {}, {}
    for name in z.namelist():
        if not name.endswith(".txt"):
            continue
        for raw in z.open(name).read().decode("utf-8", "replace").split("\n"):
            parts = raw.rstrip("\n").split("\t")
            if len(parts) < 3 or not parts[0]:
                continue
            sym, title = parts[0].strip(), parts[-1].strip()
            title = re.sub(r"\s*\((?:[^()]|\([^()]*\))*\)\s*$", "", title)
            if re.fullmatch(r"[A-Z]\d\d[A-Z]", sym):
                sub[sym] = title
            m = re.fullmatch(r"([A-Z]\d\d[A-Z]\d+)/00", sym)
            if m:
                main[m.group(1)] = title
    rows = [{"code": k, "title": v, "level": "maingroup"}
            for k, v in main.items()]
    rows += [{"code": k, "title": v, "level": "subclass"}
             for k, v in sub.items()]
    pd.DataFrame(rows).to_csv(os.path.join(DATA, "cpc_titles.csv"),
                              index=False, encoding="utf-8-sig")
    print(f"titles: maingroup {len(main):,}, subclass {len(sub):,}")
    return main, sub


def title_of(code: str, main: dict, sub: dict) -> str | None:
    if code in main:
        return main[code]
    if code[:4] in sub:
        return sub[code[:4]] + f" (subgroup {code})"
    return None


def sample_pairs(g: dict, main, sub, rng) -> dict:
    inv = {i: n for n, i in g["idx"].items()}

    def render(arr, k):
        out = []
        idxs = rng.permutation(len(arr))
        for i in idxs:
            a, b = inv[arr[i][0]], inv[arr[i][1]]
            ta, tb = title_of(a, main, sub), title_of(b, main, sub)
            if ta and tb:
                out.append({"code_a": a, "title_a": ta,
                            "code_b": b, "title_b": tb})
            if len(out) >= k:
                break
        return out

    neg_deg = degmatch_negs(g)
    return {"pos": render(g["test_pos"], N_PER),
            "neg_deg": render(neg_deg, N_PER),
            "neg_rand": render(g["test_neg"], N_PER)}


def main_fn():
    os.makedirs(DATA, exist_ok=True)
    main, sub = load_titles()
    rng = np.random.default_rng(SEED)
    sets = {
        "P1": ("full_cpc_hist_cut2018", "2021-2023"),
        "P2": ("full_cpc_v2", "2013-2018"),
    }
    for name, (glabel, window) in sets.items():
        g = load_domain(GRAPHS, glabel)
        pairs = sample_pairs(g, main, sub, rng)
        path = os.path.join(DATA, f"tasks_{name}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for kind, arr in pairs.items():
                for p in arr:
                    f.write(json.dumps({
                        "set": name, "window": window, "kind": kind, **p},
                        ensure_ascii=False) + "\n")
        n = sum(len(v) for v in pairs.values())
        print(f"{name}: {n} pairs -> {path}")


if __name__ == "__main__":
    main_fn()
