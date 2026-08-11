# llm-convergence-eval

Do large language models already know technological convergence?
This repository contains the full evaluation pipeline for a
contamination-aware, elicitation-controlled assessment of open-weight
LLMs on first-time technology-convergence prediction over the United
States patent (CPC) co-classification network, benchmarked against
structural baselines (common neighbours, Adamic-Adar, and an
identity-free graph neural network) on identical pairs.

## Framework

The evaluation crosses four design dimensions:

- **Memorization gradient.** Three otherwise identical evaluation
  sets positioned around the models' training cutoffs: `P2` (pairs
  first realized 2013-2018, network observed to 2012, fully inside
  modern training corpora), `P1` (2021-2023, observed to 2018,
  boundary), `P0` (2024-2025, observed to 2023, strictly
  post-cutoff, hence clean prediction).
- **Dual negative regimes.** Every result is reported against both
  random negatives and degree-matched negatives that reproduce the
  positives' popularity profile.
- **Elicitation ladder.** Five protocols on identical pairs:
  `L1` naive 0-100 scoring, `C1` naive two-alternative forced
  choice, `C2` debiased forced choice (declared position
  irrelevance, per-option content reasoning, both presentation
  orders), `L2` rationale-then-score, `L3` structure-injected
  scoring (a verbalized network summary is added to the prompt).
- **Identical-pair baselines.** CN, Adamic-Adar and a trained
  identity-free GraphSAGE model (GFM) are scored on exactly the
  same pairs, enabling a memorization difference-in-differences
  (each model's P2-to-P0 drop minus the graph baseline's drop).

The task sets in `data/` (9 JSONL files: 900 scoring tasks and
1,200 forced-choice questions per set) are released as a reusable
benchmark. Each record carries only public CPC codes and official
titles.

## Dependencies

- Python 3.10+, with `numpy pandas scipy scikit-learn torch
  matplotlib`
- [Ollama](https://ollama.com) with the evaluated models:
  `ollama pull llama3.1:8b` and `ollama pull qwen2.5:7b`
- The graph-construction and GFM code from
  [tech-convergence-grammar](https://github.com/jrpark16/tech-convergence-grammar),
  cloned next to this repository (or set the `TCG_DIR` environment
  variable to its path), with its full-CPC graphs built per its
  README (`full_cpc_v2`, `full_cpc_hist_cut2018`, and the raw CPC
  history extraction).
- The official CPC title list (only needed to rebuild the task
  sets from scratch): download from the CPC website
  (cooperativepatentclassification.org) and save as
  `data/CPCTitleList.zip`.

## Reproduction order

```bash
# 1. task sets (or use the released files in data/ directly)
python scripts/build_llm_tasks.py      # P1, P2
python scripts/build_p0_set.py         # P0 (+ graph through 2025)
python scripts/build_pairwise.py       # 2AFC questions
python scripts/build_struct_tasks.py   # L3 variants

# 2. LLM evaluation matrix (resumable; ~30,000 calls)
python scripts/queue_runner.py         # or llm_runner.py per job
python scripts/progress.py             # progress readout

# 3. structural baselines on identical pairs
python scripts/gfm_on_tasks.py

# 4. analysis and figures
python scripts/analyze_matrix.py
python scripts/make_figures.py
python scripts/make_fig_framework.py
```

All LLM runs use temperature 0 and a fixed seed for task
construction (42), so the pipeline is deterministic up to runtime
numerics. Every model call is cached one line per response in
`results/`, and every stage can be killed and resumed.

`llm_runner.py` also supports hosted APIs (`--provider anthropic`
or `--provider openai` with the corresponding key in the
environment) so the same protocol can be applied to other models;
the released study uses only local open-weight models.

## License

MIT
