#!/usr/bin/env python
"""Build the Kaggle upload file for the Qwen packaging diagnostic (protocol v1.0). No labels; no model calls.

Source: the original Qwen vanilla records (experiments/runs/baseline/local_qwen3_8b/outer_fold_{0..4}.jsonl), which store
the exact prompt sent. Variant A must reproduce each recorded input.request_body_sha256 exactly, or nothing is written.
Output: kaggle_upload/qwen_diag_requests_v1_0.jsonl (2,704 rows in execution order) + build manifest.
"""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
OUT = ROOT / "experiments/runs/research_validation_v1_0/qwen_prompt_delivery_diagnostic/v1_0"
SRC = ROOT / "experiments/runs/baseline/local_qwen3_8b"
PM_PATH = ROOT / "src/prompts/baseline_judge.py"
PM_SHA = "ed43178da303f20b2b5db66cb2f634b3807d0d02378fb412ab47c99a7037b85b"
SEED = 20261128
sha = lambda b: hashlib.sha256(b).hexdigest()

assert sha(PM_PATH.read_bytes()) == PM_SHA, "prompt module hash mismatch"
spec = importlib.util.spec_from_file_location("baseline_judge", PM_PATH)
pm = importlib.util.module_from_spec(spec); sys.modules["baseline_judge"] = pm; spec.loader.exec_module(pm)
SI, SCHEMA = pm.SYSTEM_INSTRUCTION, pm.RESPONSE_SCHEMA


def body(user):
    payload = {"model": "qwen3:8b", "messages": [{"role": "system", "content": SI}, {"role": "user", "content": user}],
               "stream": False, "think": False, "format": SCHEMA, "options": {"temperature": 0, "seed": 42}}
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


recs, src_hashes = [], {}
for k in range(5):
    p = SRC / f"outer_fold_{k}.jsonl"
    src_hashes[str(p.relative_to(ROOT)).replace("\\", "/")] = sha(p.read_bytes())
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("record_type") == "baseline_judgment" and r.get("status") == "success":
            recs.append(r)
assert len(recs) == 1352, len(recs)
keys = [(r["language"], str(r["query_id"]), int(r["sentence_id"]), int(r["outer_fold"])) for r in recs]
assert len(set(keys)) == 1352

rows, prefix = [], SI + "\n\n"
for r, key in zip(recs, keys):
    inp = r["input"]
    ep = inp["exact_prompt"]
    assert ep.startswith(prefix), f"exact_prompt lacks the duplicated-instruction prefix: {key}"
    user_input = ep[len(prefix):]
    assert user_input == pm.format_user_input(inp["question"], inp["context_texts"], inp["candidate_sentence"]), key
    bA, bB = body(ep), body(user_input)
    assert sha(bA.encode("utf-8")) == inp["request_body_sha256"], f"Variant A does not reproduce recorded hash: {key}"
    for v, b in (("A", bA), ("B", bB)):
        rows.append({"language": key[0], "query_id": key[1], "sentence_id": key[2], "outer_fold": key[3], "variant": v,
                     "request_body": b, "request_body_sha256": sha(b.encode("utf-8")),
                     "original_request_body_sha256": inp["request_body_sha256"]})

# execution order: seeded permutation of sentences; seeded variant order within sentence; pairs adjacent
rng = np.random.default_rng(SEED)
order = rng.permutation(1352)
flips = rng.integers(0, 2, size=1352)
ordered = []
for pos, i in enumerate(order):
    pair = [rows[2 * i], rows[2 * i + 1]]
    if flips[pos]:
        pair.reverse()
    ordered += pair
for n, r in enumerate(ordered):
    r["exec_position"] = n
up = OUT / "kaggle_upload"
up.mkdir(parents=True, exist_ok=True)
f = up / "qwen_diag_requests_v1_0.jsonl"
assert not f.exists(), "upload file already exists; refusing to overwrite"
f.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ordered), encoding="utf-8", newline="\n")
man = {"protocol": "PROTOCOL_qwen_packaging_diagnostic_v1_0.md", "rows": len(ordered), "sentences": 1352, "seed": SEED,
       "variant_A_hash_reproduced": "1352/1352", "labels_included": False, "prompt_module_sha256": PM_SHA,
       "source_record_files_sha256": src_hashes, "upload_file_sha256": sha(f.read_bytes()),
       "builder_sha256": sha(Path(__file__).read_bytes())}
(OUT / "build_manifest_v1_0.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
print(json.dumps({k: man[k] for k in ("rows", "variant_A_hash_reproduced", "upload_file_sha256")}))
