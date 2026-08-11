"""Read queue progress as a percentage of the full call matrix."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results")

# target matrix: (file pattern, target count)
TARGETS = []
for m in ("llama3.1-8b", "qwen2.5-7b"):
    for s in ("P0", "P1", "P2"):
        TARGETS.append((f"ollama_{m}_C1_{s}.jsonl", 1200))
        TARGETS.append((f"ollama_{m}_C2_{s}.jsonl", 1200))
        for lev in ("L1", "L2", "L3"):
            TARGETS.append((f"ollama_{m}_{lev}_{s}.jsonl", 900))


def count(path):
    if not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8") as f:
        return sum(1 for _ in f)


def main():
    total_done = total_target = 0
    lines = []
    for fname, tgt in TARGETS:
        n = min(count(os.path.join(RES, fname)), tgt)
        total_done += n
        total_target += tgt
        tag = fname.replace("ollama_", "").replace(".jsonl", "")
        if n >= tgt:
            lines.append(f"  [done] {tag}")
        elif n > 0:
            lines.append(f"  [{n/tgt:5.1%}] {tag}  ({n}/{tgt})")
        else:
            lines.append(f"  [wait] {tag}")
    pct = total_done / total_target
    bar = "#" * int(pct * 30)
    print(f"TOTAL {pct:.1%}  [{bar:<30}]  {total_done:,}/{total_target:,}")
    for ln in lines:
        print(ln)


if __name__ == "__main__":
    main()
