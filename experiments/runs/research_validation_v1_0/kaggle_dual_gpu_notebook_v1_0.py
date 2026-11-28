#!/usr/bin/env python
"""Generic dual-GPU Kaggle notebook generator (v1.0) for byte-exact Ollama request replay.

Two `ollama serve` processes (one per T4, CUDA_VISIBLE_DEVICES=0/1, ports 11434/11435) share one model store. Two worker
threads pull requests from ONE queue in exec_position order, so a run stopped by the time budget has completed a prefix
of the frozen order (up to the two in-flight calls). Each request body is POSTed byte-for-byte (sha-256 re-checked).
Results are appended (thread-safe) to /kaggle/working/<results>, then a manifest with the results hash is written.

Usage: imported by per-run make_notebook scripts via make(cfg, out_path).
"""
import json
from pathlib import Path

TEMPLATE_SETUP = r"""import glob, hashlib, json, os, subprocess, time, urllib.request, datetime, threading, queue
CFG = __CFG__
REQ = glob.glob('/kaggle/input/**/' + CFG['request_file'], recursive=True)
assert len(REQ) == 1, f'expected exactly one request file, found {REQ}'
REQ = REQ[0]
sha = lambda b: hashlib.sha256(b).hexdigest()
assert sha(open(REQ, 'rb').read()) == CFG['request_sha256'], 'request file hash mismatch: wrong or modified upload'
rows = [json.loads(l) for l in open(REQ, encoding='utf-8') if l.strip()]
assert len(rows) == CFG['n_rows'] and all(sha(r['request_body'].encode('utf-8')) == r['request_body_sha256'] for r in rows)
rows.sort(key=lambda r: r['exec_position'])
print('request file OK:', REQ, len(rows))
gpus = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout
print(gpus)
N_GPU = min(2, gpus.count('GPU '))
assert N_GPU >= 1, 'no GPU: set Accelerator = GPU T4 x2'"""

TEMPLATE_INSTALL = r"""subprocess.run('apt-get -qq update >/dev/null 2>&1; apt-get -qq install -y zstd pciutils >/dev/null 2>&1', shell=True)
r = subprocess.run(f"curl -fsSL https://ollama.com/install.sh | OLLAMA_VERSION={CFG['ollama_version']} sh", shell=True, capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-1500:])
HOSTS = []
for g in range(N_GPU):
    port = 11434 + g
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), OLLAMA_HOST=f'127.0.0.1:{port}', OLLAMA_NUM_PARALLEL='1', OLLAMA_MAX_LOADED_MODELS='1')
    subprocess.Popen(f'nohup ollama serve > /kaggle/working/ollama_server_gpu{g}.log 2>&1 &', shell=True, env=env)
    HOSTS.append(f'http://127.0.0.1:{port}')
vers = []
for h in HOSTS:
    for _ in range(90):
        try:
            vers.append(json.loads(urllib.request.urlopen(h + '/api/version', timeout=5).read())['version']); break
        except Exception:
            time.sleep(2)
print('ollama versions:', vers)
assert len(vers) == len(HOSTS) and all(v == CFG['ollama_version'] for v in vers), 'Ollama version mismatch; stop and report: ' + str(vers)
"""

TEMPLATE_PULL = r"""env0 = dict(os.environ, OLLAMA_HOST='127.0.0.1:11434')
r = subprocess.run(['ollama', 'pull', 'qwen3:8b'], capture_output=True, text=True, env=env0); print(r.stdout[-500:], r.stderr[-500:])
digests = []
for h in HOSTS:
    tags = json.loads(urllib.request.urlopen(h + '/api/tags', timeout=30).read())
    m = [x for x in tags['models'] if x['name'] in ('qwen3:8b', 'qwen3:8b:latest')]
    digests.append(m[0]['digest'] if m else None)
digest = digests[0]
print('qwen3:8b digests:', digests)
assert all(d and d.startswith(CFG['digest_prefix']) for d in digests), 'MODEL DIGEST MISMATCH: do not continue; report this digest'"""

TEMPLATE_RUN = r"""OUT = '/kaggle/working/' + CFG['results_file']
done = set()
if os.path.exists(OUT):
    for l in open(OUT, encoding='utf-8'):
        if l.strip():
            x = json.loads(l)
            if x.get('status') == 'success': done.add(x['exec_position'])
q = queue.Queue()
for r in rows:
    if r['exec_position'] not in done: q.put(r)
started = datetime.datetime.utcnow().isoformat() + 'Z'
T0 = time.time(); BUDGET = CFG['time_budget_hours'] * 3600
lock = threading.Lock(); fh = open(OUT, 'a', encoding='utf-8'); count = [0]; budget_hit = [False]
ID_KEYS = CFG['id_keys']

def valid(content):
    try:
        p = json.loads(content)
    except Exception:
        return None, 'json_parse_error'
    if not isinstance(p, dict) or set(p) != {'verdict', 'rationale'}: return None, 'bad_keys'
    if p['verdict'] not in ('Supported', 'Not Supported'): return None, 'bad_verdict'
    if not isinstance(p['rationale'], str) or not p['rationale'].strip(): return None, 'empty_rationale'
    return p, None

def work(host, gpu):
    while True:
        if time.time() - T0 > BUDGET:
            budget_hit[0] = True; return
        try:
            r = q.get_nowait()
        except queue.Empty:
            return
        body = r['request_body'].encode('utf-8')
        assert sha(body) == r['request_body_sha256']
        errors = []; rec = None
        for attempt in range(1, CFG['max_attempts'] + 1):
            t0 = time.perf_counter()
            try:
                req = urllib.request.Request(host + '/api/chat', data=body, headers={'Content-Type': 'application/json'}, method='POST')
                raw = urllib.request.urlopen(req, timeout=CFG['timeout_s']).read().decode('utf-8')
                lat = time.perf_counter() - t0
                resp = json.loads(raw)
                pe, ec = resp.get('prompt_eval_count'), resp.get('eval_count')
                if CFG.get('num_ctx') and (pe is None or ec is None or pe + ec >= CFG['num_ctx']):
                    rec = {k: r[k] for k in ID_KEYS}
                    rec.update(status='failure', reason='token_guard_breach', prompt_eval_count=pe, eval_count=ec, retry_errors=errors, gpu=gpu, raw_response=raw)
                    break
                parsed, why = valid((resp.get('message') or {}).get('content'))
                if parsed is None:
                    raise ValueError(why)
                rec = {k: r[k] for k in ID_KEYS}
                rec.update(status='success', attempt=attempt, retry_errors=errors, verdict=parsed['verdict'], rationale=parsed['rationale'],
                           latency_s=lat, gpu=gpu, model=resp.get('model'), usage={'prompt_eval_count': pe, 'eval_count': ec,
                           'total_duration': resp.get('total_duration'), 'load_duration': resp.get('load_duration')},
                           raw_response=raw, utc=datetime.datetime.utcnow().isoformat() + 'Z')
                break
            except Exception as ex:
                errors.append(f'attempt {attempt}: {type(ex).__name__}: {str(ex)[:300]}')
                time.sleep(CFG['backoff_fixed_s'] if CFG.get('backoff_fixed_s') else min(2 ** attempt, 30))
        if rec is None:
            rec = {k: r[k] for k in ID_KEYS}
            rec.update(status='failure', reason='attempts_exhausted', retry_errors=errors, gpu=gpu, utc=datetime.datetime.utcnow().isoformat() + 'Z')
        with lock:
            fh.write(json.dumps(rec, ensure_ascii=False) + '\n'); fh.flush()
            count[0] += 1
            if count[0] % 200 == 0:
                print(count[0], 'done', time.strftime('%H:%M:%S'), 'queue left', q.qsize(), flush=True)

threads = [threading.Thread(target=work, args=(h, g)) for g, h in enumerate(HOSTS)]
[t.start() for t in threads]; [t.join() for t in threads]
fh.close()
print('finished; budget hit:', budget_hit[0], '| not started:', q.qsize())"""

TEMPLATE_MANIFEST = r"""res = [json.loads(l) for l in open(OUT, encoding='utf-8') if l.strip()]
ok = {x['exec_position'] for x in res if x['status'] == 'success'}
man = {'protocol': CFG['protocol'], 'request_file_sha256': CFG['request_sha256'], 'ollama_version': vers[0], 'ollama_versions': vers,
       'model_digest': digest, 'model_digests': digests, 'n_gpu_servers': len(HOSTS), 'run_started_utc': started,
       'run_finished_utc': datetime.datetime.utcnow().isoformat() + 'Z', 'time_budget_hours': CFG['time_budget_hours'],
       'time_budget_hit': budget_hit[0], 'success_positions': len(ok), 'expected': CFG['n_rows'],
       'failure_records': sum(x['status'] == 'failure' for x in res), 'gpu': gpus, 'results_sha256': sha(open(OUT, 'rb').read())}
json.dump(man, open('/kaggle/working/' + CFG['manifest_file'], 'w'), indent=1)
print(json.dumps({k: man[k] for k in ('success_positions', 'expected', 'failure_records', 'time_budget_hit', 'ollama_version', 'model_digest')}, indent=1))"""


def make(cfg: dict, title: str, out_path: Path):
    cells = [
        ("markdown", f"# {title}\nReplays {cfg['n_rows']:,} pre-built Ollama requests byte-for-byte on two T4 GPUs.\n"
                     "**Settings:** Accelerator = **GPU T4 x2**, Internet = ON. Then **Save Version → Save & Run All (Commit)**.\n"
                     f"Outputs (version *Output* tab): `{cfg['results_file']}`, `{cfg['manifest_file']}`, `ollama_server_gpu0.log`, `ollama_server_gpu1.log`."),
        ("code", TEMPLATE_SETUP.replace("__CFG__", repr(cfg))),
        ("code", TEMPLATE_INSTALL), ("code", TEMPLATE_PULL), ("code", TEMPLATE_RUN), ("code", TEMPLATE_MANIFEST)]
    for t, s in cells:
        if t == "code":
            compile(s, "cell", "exec")
    nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}},
          "cells": [{"cell_type": t, "metadata": {}, "source": s.splitlines(keepends=True), **({"outputs": [], "execution_count": None} if t == "code" else {})} for t, s in cells]}
    out_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("written", out_path)
