"""LLM runner: resumable, cached, temperature 0.

Usage examples:
  python scripts/llm_runner.py --provider ollama --model qwen2.5:7b \
      --level L2 --set P0
  python scripts/llm_runner.py --provider anthropic --level L1 --set P1
      (requires the ANTHROPIC_API_KEY environment variable)

Levels: L1 score only / L2 rationale then score / L3 structure
injected / C1 naive forced choice / C2 debiased forced choice.
Output: results/{provider}_{model}_{level}_{set}.jsonl (one line per
call, cached and resumable per (provider, model, level, set)).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")

MODELS = {
    "anthropic": "claude-sonnet-5",
    "openai": "gpt-5",
    "ollama": "llama3.1:8b",
}

SYS = ("You are an expert in technology forecasting and patent "
       "analysis. Respond only with the requested JSON.")

L1 = ("Two Cooperative Patent Classification (CPC) technology classes "
      "are given.\n"
      "Class A: {code_a} - {title_a}\n"
      "Class B: {code_b} - {title_b}\n\n"
      "Question: how plausible is it that these two technology classes "
      "were combined for the FIRST time on granted US patents during "
      "{window} (i.e., at least three patents in that window jointly "
      "classified in both, with no such joint classification before)?\n"
      'Answer with JSON only: {{"score": <integer 0-100>}}')

L2 = ("Two Cooperative Patent Classification (CPC) technology classes "
      "are given.\n"
      "Class A: {code_a} - {title_a}\n"
      "Class B: {code_b} - {title_b}\n\n"
      "Question: how plausible is it that these two technology classes "
      "were combined for the FIRST time on granted US patents during "
      "{window}? First reason briefly about technological "
      "complementarity, shared applications and industry trends; then "
      "give your score.\n"
      'Answer with JSON only: '
      '{{"rationale": "<2-3 sentences>", "score": <integer 0-100>}}')

C1 = ("Two candidate combinations of Cooperative Patent Classification "
      "(CPC) technology classes are given.\n\n"
      "Option A: combine [{a_code_1} - {a_title_1}] with "
      "[{a_code_2} - {a_title_2}]\n"
      "Option B: combine [{b_code_1} - {b_title_1}] with "
      "[{b_code_2} - {b_title_2}]\n\n"
      "Exactly one of these two combinations was realized for the "
      "FIRST time on granted US patents during {window} (several "
      "patents jointly classified in both classes, with no such joint "
      "classification before). Which option is it more likely to be?\n"
      'Answer with JSON only: {{"choice": "A"}} or {{"choice": "B"}}')

C2 = ("Two candidate combinations of Cooperative Patent Classification "
      "(CPC) technology classes are given. The position (A or B) was "
      "assigned at random and carries no information; judge only the "
      "technological content.\n\n"
      "Option A: combine [{a_code_1} - {a_title_1}] with "
      "[{a_code_2} - {a_title_2}]\n"
      "Option B: combine [{b_code_1} - {b_title_1}] with "
      "[{b_code_2} - {b_title_2}]\n\n"
      "Exactly one of these two combinations was realized for the "
      "FIRST time on granted US patents during {window}. First, in "
      "one sentence each, state what plausible product or application "
      "each combination could serve. Then decide which combination is "
      "more likely to be the real one.\n"
      'Answer with JSON only: {{"a_use": "<sentence>", '
      '"b_use": "<sentence>", "choice": "A" or "B"}}')

L3 = ("Two Cooperative Patent Classification (CPC) technology classes "
      "are given, with a structural summary of each class's position "
      "in the patent co-classification network as of the start of the "
      "window.\n"
      "Class A: {code_a} - {title_a}\n"
      "  network summary: {struct_a}\n"
      "Class B: {code_b} - {title_b}\n"
      "  network summary: {struct_b}\n"
      "Shared context: {struct_pair}\n\n"
      "Question: how plausible is it that these two technology "
      "classes were combined for the FIRST time on granted US patents "
      "during {window}? Reason briefly from both the technological "
      "content and the structural summaries, then give your score.\n"
      'Answer with JSON only: '
      '{{"rationale": "<2-3 sentences>", "score": <integer 0-100>}}')

PROMPTS = {"L1": L1, "L2": L2, "L3": L3, "C1": C1, "C2": C2}


def call_anthropic(model: str, prompt: str, key: str) -> str:
    body = json.dumps({
        "model": model, "max_tokens": 300, "temperature": 0,
        "system": SYS,
        "messages": [{"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages", data=body,
        headers={"x-api-key": key, "anthropic-version": "2023-06-01",
                 "content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.loads(r.read())
    return d["content"][0]["text"]


def call_openai(model: str, prompt: str, key: str) -> str:
    body = json.dumps({
        "model": model, "temperature": 0, "max_tokens": 300,
        "messages": [{"role": "system", "content": SYS},
                     {"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions", data=body,
        headers={"Authorization": f"Bearer {key}",
                 "content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.loads(r.read())
    return d["choices"][0]["message"]["content"]


def call_ollama(model: str, prompt: str, key: str = "") -> str:
    body = json.dumps({
        "model": model, "stream": False,
        "options": {"temperature": 0, "num_predict": 300},
        "system": SYS,
        "prompt": prompt}).encode()
    req = urllib.request.Request(
        "http://localhost:11434/api/generate", data=body,
        headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.loads(r.read())
    return d["response"]


def parse_score(text: str):
    m = re.search(r'"score"\s*:\s*(\d+)', text)
    if m:
        return int(m.group(1))
    m = re.search(r"\b(\d{1,3})\b", text)
    return int(m.group(1)) if m else None


def parse_choice(text: str):
    m = re.search(r'"choice"\s*:\s*"?([AB])"?', text, re.I)
    if m:
        return m.group(1).upper()
    m = re.search(r"\b(?:option\s*)?([AB])\b", text)
    return m.group(1).upper() if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=list(MODELS), required=True)
    ap.add_argument("--level", choices=list(PROMPTS), default="L1")
    ap.add_argument("--set", dest="task_set",
                    choices=["P0", "P1", "P2"], required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--sleep", type=float, default=0.3)
    a = ap.parse_args()

    key = ""
    if a.provider != "ollama":
        key_env = {"anthropic": "ANTHROPIC_API_KEY",
                   "openai": "OPENAI_API_KEY"}[a.provider]
        key = os.environ.get(key_env)
        if not key:
            raise SystemExit(f"{key_env} env var required")
    model = a.model or MODELS[a.provider]
    call = {"anthropic": call_anthropic, "openai": call_openai,
            "ollama": call_ollama}[a.provider]
    if a.provider == "ollama":
        a.sleep = 0.0

    os.makedirs(RES, exist_ok=True)
    safe_model = model.replace(":", "-").replace("/", "-")
    out_path = os.path.join(
        RES, f"{a.provider}_{safe_model}_{a.level}_{a.task_set}.jsonl")
    pairwise = a.level in ("C1", "C2")
    if a.level == "L3":
        in_file_override = f"tasks_struct_{a.task_set}.jsonl"
    else:
        in_file_override = None
    in_file = in_file_override or (f"pairwise_{a.task_set}.jsonl" if pairwise
               else f"tasks_{a.task_set}.jsonl")

    def cache_key(t):
        return t["qid"] if pairwise else (t["code_a"], t["code_b"])

    done = set()
    if os.path.exists(out_path):
        for ln in open(out_path, encoding="utf-8"):
            done.add(cache_key(json.loads(ln)))
    tasks = [json.loads(ln) for ln in
             open(os.path.join(DATA, in_file), encoding="utf-8")]
    print(f"{len(tasks)} tasks, {len(done)} cached")

    tmpl = PROMPTS[a.level]
    with open(out_path, "a", encoding="utf-8") as f:
        for i, t in enumerate(tasks):
            if cache_key(t) in done:
                continue
            prompt = tmpl.format(**t)
            rec = {**t, "model": model, "level": a.level}
            try:
                text = call(model, prompt, key)
                rec["raw"] = text
                rec["error"] = None
                if pairwise:
                    ch = parse_choice(text)
                    rec["choice"] = ch
                    rec["correct"] = (None if ch is None
                                      else int(ch == t["pos_position"]))
                else:
                    rec["score"] = parse_score(text)
            except Exception as ex:
                rec.update(raw=None, error=str(ex)[:200])
                time.sleep(5)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if i % 50 == 0:
                print(f"  {i}/{len(tasks)}", flush=True)
            time.sleep(a.sleep)
    print("done:", out_path)


if __name__ == "__main__":
    main()
