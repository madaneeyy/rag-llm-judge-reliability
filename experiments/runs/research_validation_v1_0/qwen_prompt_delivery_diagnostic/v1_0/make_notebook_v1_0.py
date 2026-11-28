#!/usr/bin/env python
"""Writes kaggle_upload/qwen_packaging_diagnostic_v1_0.ipynb (protocol v1.0). Run once locally."""
import json
from pathlib import Path

OUT = Path("experiments/runs/research_validation_v1_0/qwen_prompt_delivery_diagnostic/v1_0/kaggle_upload/qwen_packaging_diagnostic_v1_0.ipynb")

cells = [
("markdown", """# Qwen3-8B prompt-packaging diagnostic (protocol v1.0)
Runs 2,704 pre-built Ollama requests (1,352 sentences × 2 packaging variants), byte-identical to the request bodies in the uploaded dataset.
**Settings:** Accelerator = GPU T4 (×1 or ×2), Internet = ON. Then **Save Version → Save & Run All (Commit)**.
Outputs (in the version's *Output* tab): `qwen_diag_results_v1_0.jsonl`, `qwen_diag_run_manifest_v1_0.json`, `ollama_server.log`."""),
("code", r"""import glob, hashlib, json, os, subprocess, time, urllib.request, datetime, random
REQ = glob.glob('/kaggle/input/**/qwen_diag_requests_v1_0.jsonl', recursive=True)
assert len(REQ) == 1, f'expected exactly one request file, found {REQ}'
REQ = REQ[0]
EXPECTED_REQ_SHA = '8f7c459c45a054c0bdf378183ce7090eca39993417fb1cb3bcc9016b4d9a9aaa'
sha = lambda b: hashlib.sha256(b).hexdigest()
assert sha(open(REQ, 'rb').read()) == EXPECTED_REQ_SHA, 'request file hash mismatch: wrong or modified upload'
rows = [json.loads(l) for l in open(REQ, encoding='utf-8') if l.strip()]
assert len(rows) == 2704 and all(sha(r['request_body'].encode('utf-8')) == r['request_body_sha256'] for r in rows)
print('request file OK:', REQ, len(rows))
print(subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout)"""),
("code", r"""# Install the pinned Ollama version (same as the original baseline) and start the server
subprocess.run('apt-get -qq update >/dev/null 2>&1; apt-get -qq install -y zstd pciutils >/dev/null 2>&1', shell=True)
r = subprocess.run('curl -fsSL https://ollama.com/install.sh | OLLAMA_VERSION=0.34.2 sh', shell=True, capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-1500:])
srv = subprocess.Popen('nohup ollama serve > /kaggle/working/ollama_server.log 2>&1 &', shell=True)
HOST = 'http://127.0.0.1:11434'
for _ in range(60):
    try:
        ver = json.loads(urllib.request.urlopen(HOST + '/api/version', timeout=5).read())['version']; break
    except Exception:
        time.sleep(2)
print('ollama version:', ver)
assert ver == '0.34.2', f'Ollama version {ver} != 0.34.2 (protocol requires 0.34.2); stop and report'"""),
("code", r"""# Pull the model and verify its digest (protocol: must start with 500a1f067a9f)
r = subprocess.run(['ollama', 'pull', 'qwen3:8b'], capture_output=True, text=True); print(r.stdout[-500:], r.stderr[-500:])
tags = json.loads(urllib.request.urlopen(HOST + '/api/tags', timeout=30).read())
m = [x for x in tags['models'] if x['name'] in ('qwen3:8b', 'qwen3:8b:latest')]
digest = m[0]['digest'] if m else None
print('qwen3:8b digest:', digest)
assert digest and digest.startswith('500a1f067a9f'), 'MODEL DIGEST MISMATCH: do not continue; report this digest'
ps = subprocess.run(['ollama', 'ps'], capture_output=True, text=True).stdout
print(ps)"""),
("code", r"""# Run all calls (append-only, resumable). Same retry/timeout policy as the original runner.
OUT = '/kaggle/working/qwen_diag_results_v1_0.jsonl'
done = set()
if os.path.exists(OUT):
    for l in open(OUT, encoding='utf-8'):
        if l.strip():
            x = json.loads(l)
            if x.get('status') == 'success': done.add(x['exec_position'])
started = datetime.datetime.utcnow().isoformat() + 'Z'
ps_samples = []
with open(OUT, 'a', encoding='utf-8') as fh:
    for r in rows:
        if r['exec_position'] in done: continue
        body = r['request_body'].encode('utf-8')
        assert sha(body) == r['request_body_sha256']
        errors = []
        for attempt in range(1, 4):
            t0 = time.perf_counter()
            try:
                req = urllib.request.Request(HOST + '/api/chat', data=body, headers={'Content-Type': 'application/json'}, method='POST')
                raw = urllib.request.urlopen(req, timeout=180).read().decode('utf-8')
                lat = time.perf_counter() - t0
                resp = json.loads(raw)
                content = resp['message']['content']
                parsed = json.loads(content)
                assert isinstance(parsed, dict) and set(parsed) == {'verdict', 'rationale'}, f'bad keys {list(parsed)}'
                assert parsed['verdict'] in ('Supported', 'Not Supported'), 'bad verdict'
                assert isinstance(parsed['rationale'], str) and parsed['rationale'].strip(), 'empty rationale'
                rec = {k: r[k] for k in ('exec_position', 'language', 'query_id', 'sentence_id', 'outer_fold', 'variant', 'request_body_sha256')}
                rec.update(status='success', attempt=attempt, retry_errors=errors, verdict=parsed['verdict'], rationale=parsed['rationale'],
                           latency_s=lat, model=resp.get('model'), usage={k: resp.get(k) for k in ('prompt_eval_count', 'eval_count', 'total_duration', 'load_duration')},
                           raw_response=raw, utc=datetime.datetime.utcnow().isoformat() + 'Z')
                fh.write(json.dumps(rec, ensure_ascii=False) + '\n'); fh.flush()
                break
            except Exception as ex:
                errors.append(f'attempt {attempt}: {type(ex).__name__}: {str(ex)[:300]}')
                time.sleep(2.0)
        else:
            rec = {k: r[k] for k in ('exec_position', 'language', 'query_id', 'sentence_id', 'outer_fold', 'variant', 'request_body_sha256')}
            rec.update(status='failure', retry_errors=errors, utc=datetime.datetime.utcnow().isoformat() + 'Z')
            fh.write(json.dumps(rec, ensure_ascii=False) + '\n'); fh.flush()
        if r['exec_position'] % 200 == 0:
            ps_samples.append(subprocess.run(['ollama', 'ps'], capture_output=True, text=True).stdout)
            print(r['exec_position'], 'done', time.strftime('%H:%M:%S'), flush=True)
print('finished')"""),
("code", r"""# Summary + manifest
res = [json.loads(l) for l in open(OUT, encoding='utf-8') if l.strip()]
ok = {x['exec_position'] for x in res if x['status'] == 'success'}
man = {'protocol': 'PROTOCOL_qwen_packaging_diagnostic_v1_0.md', 'request_file_sha256': EXPECTED_REQ_SHA, 'ollama_version': ver,
       'model_digest': digest, 'run_started_utc': started, 'run_finished_utc': datetime.datetime.utcnow().isoformat() + 'Z',
       'success_positions': len(ok), 'expected': 2704, 'failure_records': sum(x['status'] == 'failure' for x in res),
       'gpu': subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout, 'ollama_ps_samples': ps_samples,
       'results_sha256': sha(open(OUT, 'rb').read())}
json.dump(man, open('/kaggle/working/qwen_diag_run_manifest_v1_0.json', 'w'), indent=1)
print(json.dumps({k: man[k] for k in ('success_positions', 'expected', 'failure_records', 'ollama_version', 'model_digest')}, indent=1))"""),
]
nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}},
      "cells": [{"cell_type": t, "metadata": {}, "source": s.splitlines(keepends=True), **({"outputs": [], "execution_count": None} if t == "code" else {})} for t, s in cells]}
OUT.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("written", OUT)
