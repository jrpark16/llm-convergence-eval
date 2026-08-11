"""Sequential job queue for the full evaluation matrix (resumable).

Runs every (model, level, set) combination through llm_runner.py in
order. Each job is cached per response, so the queue can be killed
and relaunched at any time without losing work. Run detached for long
runs, e.g. on Windows PowerShell:

  Start-Process python -ArgumentList '-X','utf8','scripts/queue_runner.py'

Progress is appended to queue_log.txt; per-call progress is visible
via scripts/progress.py. Note: L3 jobs require
scripts/build_struct_tasks.py to have been run first.
"""
import datetime
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LOG = os.path.join(ROOT, "queue_log.txt")

MODELS = ["qwen2.5:7b", "llama3.1:8b"]
LEVELS = ["L1", "C1", "C2", "L2", "L3"]
SETS = ["P2", "P0", "P1"]

JOBS = [(m, lev, s) for m in MODELS for lev in LEVELS for s in SETS]


def log(msg):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"[{datetime.datetime.now():%m-%d %H:%M:%S}] {msg}\n")


def main():
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    log(f"QUEUE START pid={os.getpid()} jobs={len(JOBS)}")
    for model, level, task_set in JOBS:
        log(f"running {model} {level} {task_set}")
        r = subprocess.run(
            [sys.executable, "-X", "utf8",
             os.path.join(HERE, "llm_runner.py"),
             "--provider", "ollama", "--model", model,
             "--level", level, "--set", task_set],
            cwd=ROOT, env=env, capture_output=True, text=True)
        if r.returncode != 0:
            log(f"  FAILED rc={r.returncode}: {(r.stderr or '')[-300:]}")
        else:
            log(f"  ok {model} {level} {task_set}")
    log("QUEUE COMPLETE")


if __name__ == "__main__":
    main()
