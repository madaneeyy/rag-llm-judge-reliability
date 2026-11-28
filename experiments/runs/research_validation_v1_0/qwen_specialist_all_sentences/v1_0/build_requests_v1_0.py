#!/usr/bin/env python
"""Build the Kaggle upload for the Qwen 'specialists on all sentences' diagnostic (protocol v1.0). No labels; no model calls.

For every one of the 1,352 MEMERAG-EXT outer-test sentences, build the Qwen3-8B ANI-specialist and CON-specialist request
bodies exactly as the frozen outer-test verifier runner built them (system = frozen instruction, user = formatted input,
schema/options as in scripts/33). Replication check: for the 587 sentences that were originally routed, the rebuilt body for
the routed verifier must reproduce the recorded request_body_sha256 exactly, or nothing is written.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
OUT = ROOT / "experiments/runs/research_validation_v1_0/qwen_specialist_all_sentences/v1_0"
BASE = ROOT / "experiments/runs/baseline/local_qwen3_8b"
VER = ROOT / "experiments/runs/fajc_rag/outer_test_verifiers_v1_2/local_qwen3_8b"
INSTR_SHA = {"ani": "b63625854a3d58244539689f18c72ecc0c444e6018f25499a999db2f3445462b",
             "con": "03136fe8aa89f55676c7758d65b313264f7326f5136c2e6ff421e75c0c1445d3"}
SEED = 20261129
SCHEMA = {"type": "object", "additionalProperties": False,
          "properties": {"verdict": {"type": "string", "enum": ["Supported", "Not Supported"]},
                         "rationale": {"type": "string", "minLength": 1}},
          "required": ["verdict", "rationale"]}
sha = lambda b: hashlib.sha256(b).hexdigest()


def fmt(question, contexts, candidate):  # identical to scripts/33 format_user_input
    s = ["QUESTION", question.strip(), "", "CONTEXT"]
    for i, p in enumerate(contexts, start=1):
        s += [f"[Passage {i}]", p.strip(), ""]
    s += ["CANDIDATE ANSWER SENTENCE", candidate.strip(), "", "Evaluate the candidate answer sentence using the rules above."]
    return "\n".join(s)


def body(instr, user):
    payload = {"model": "qwen3:8b", "messages": [{"role": "system", "content": instr}, {"role": "user", "content": user}],
               "stream": False, "think": False, "format": SCHEMA, "options": {"temperature": 0, "seed": 42}}
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def jsonl(p):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


hashes = {}
# original specialist records (routed sentences only)
orig, instr = {}, {}
for v in ("ani", "con"):
    p = VER / f"{v}.jsonl"
    hashes[str(p.relative_to(ROOT)).replace("\\", "/")] = sha(p.read_bytes())
    for r in jsonl(p):
        if r.get("record_type") == "fajc_outer_test_verifier_judgment" and r.get("status") == "success":
            k = (r["language"], str(r["query_id"]), int(r["sentence_id"]))
            assert k not in orig, k
            orig[k] = (v, r)
            si = r["input"]["system_instruction"]
            assert sha(si.encode("utf-8")) == INSTR_SHA[v], f"{v} instruction hash mismatch"
            instr[v] = si
assert len(orig) == 587 and set(instr) == {"ani", "con"}, (len(orig), set(instr))

# all sentences from the original vanilla records (question/contexts/candidate)
sents = []
for k in range(5):
    p = BASE / f"outer_fold_{k}.jsonl"
    hashes[str(p.relative_to(ROOT)).replace("\\", "/")] = sha(p.read_bytes())
    for r in jsonl(p):
        if r.get("record_type") == "baseline_judgment" and r.get("status") == "success":
            sents.append(r)
assert len(sents) == 1352

rows, reproduced = [], 0
for r in sents:
    key = (r["language"], str(r["query_id"]), int(r["sentence_id"]))
    inp = r["input"]
    user = fmt(str(inp["question"]), list(inp["context_texts"]), str(inp["candidate_sentence"]))
    for v in ("ani", "con"):
        b = body(instr[v], user)
        if key in orig and orig[key][0] == v:
            o = orig[key][1]
            assert user == o["input"]["user_text"], f"user text differs from original specialist record: {key}"
            assert sha(b.encode("utf-8")) == o["request_body_sha256"], f"body does not reproduce recorded hash: {key} {v}"
            reproduced += 1
        rows.append({"language": key[0], "query_id": key[1], "sentence_id": key[2], "outer_fold": int(r["outer_fold"]),
                     "variant": v.upper(), "request_body": b, "request_body_sha256": sha(b.encode("utf-8"))})
assert reproduced == 587, reproduced

rng = np.random.default_rng(SEED)
order, flips = rng.permutation(1352), rng.integers(0, 2, size=1352)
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
f = up / "qwen_spec_requests_v1_0.jsonl"
assert not f.exists(), "upload file already exists; refusing to overwrite"
f.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ordered), encoding="utf-8", newline="\n")
man = {"protocol": "PROTOCOL_qwen_specialist_all_sentences_v1_0.md", "rows": len(ordered), "sentences": 1352, "seed": SEED,
       "routed_bodies_hash_reproduced": f"{reproduced}/587", "labels_included": False, "instruction_sha256": INSTR_SHA,
       "source_files_sha256": hashes, "upload_file_sha256": sha(f.read_bytes()), "builder_sha256": sha(Path(__file__).read_bytes())}
(OUT / "build_manifest_v1_0.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
print(json.dumps({k: man[k] for k in ("rows", "routed_bodies_hash_reproduced", "upload_file_sha256")}))
