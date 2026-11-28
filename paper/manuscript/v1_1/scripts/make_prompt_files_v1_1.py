#!/usr/bin/env python
"""Writes the verbatim prompt texts for Appendix B to paper/manuscript/v1_1/latex/prompts/*.txt.

Source: the system messages inside the byte-exact request files of the two Qwen3-8B re-runs
(run 1: vanilla, single-instruction variant B; run 2: ANI and CON specialists). Each text is checked against its
recorded SHA-256 prefix before writing. The vanilla prompt has lines up to 128 characters, so its lines are wrapped
at 78 characters for display (wrapping only; no word is changed). The specialist prompts are written unchanged.

Usage (repo root):  python paper/manuscript/v1_1/scripts/make_prompt_files_v1_1.py
"""
import hashlib
import json
import textwrap
from pathlib import Path

RV = Path("experiments/runs/research_validation_v1_0")
OUT = Path("paper/manuscript/v1_1/latex/prompts"); OUT.mkdir(exist_ok=True)
SRC = {
    "vanilla": (RV / "qwen_prompt_delivery_diagnostic/v1_0/kaggle_upload/qwen_diag_requests_v1_0.jsonl", "B", "e852f4834d56"),
    "ani": (RV / "qwen_specialist_all_sentences/v1_0/kaggle_upload/qwen_spec_requests_v1_0.jsonl", "ANI", "b63625854a3d"),
    "con": (RV / "qwen_specialist_all_sentences/v1_0/kaggle_upload/qwen_spec_requests_v1_0.jsonl", "CON", "03136fe8aa89"),
}


def system_message(path, variant):
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if r["variant"] == variant:
            return json.loads(r["request_body"])["messages"][0]["content"]
    raise KeyError(variant)


def wrap(text, width=78):
    out = []
    for line in text.splitlines():
        if len(line) <= width:
            out.append(line); continue
        indent = len(line) - len(line.lstrip(" -0123456789."))
        out.extend(textwrap.wrap(line, width=width, subsequent_indent=" " * indent, break_long_words=False, break_on_hyphens=False))
    return "\n".join(out) + "\n"


for name, (path, variant, prefix) in SRC.items():
    text = system_message(path, variant)
    assert hashlib.sha256(text.encode("utf-8")).hexdigest().startswith(prefix), f"hash mismatch for {name}"
    shown = wrap(text) if name == "vanilla" else text.rstrip("\n") + "\n"
    assert " ".join(shown.split()) == " ".join(text.split()), f"wrapping changed words in {name}"
    assert max(len(x) for x in shown.splitlines()) <= 80
    (OUT / f"{name}.txt").write_text(shown, encoding="utf-8", newline="\n")
    print("written", name, "lines", len(shown.splitlines()))
