"""Locate the tech-convergence-grammar repository.

The graph construction and GFM training code lives in
https://github.com/jrpark16/tech-convergence-grammar. Clone it next to
this repository (or point the TCG_DIR environment variable at it) and
run its graph-building steps first. This module exposes the paths that
the scripts here import from.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

TECH = os.environ.get("TCG_DIR") or os.path.normpath(
    os.path.join(ROOT, "..", "tech-convergence-grammar"))
if not os.path.isdir(TECH):
    raise FileNotFoundError(
        "tech-convergence-grammar repository not found: clone it next "
        "to this repository or set the TCG_DIR environment variable")

IF_SRC = os.path.join(TECH, "src")
GRAPHS = os.path.join(TECH, "output", "graphs")
