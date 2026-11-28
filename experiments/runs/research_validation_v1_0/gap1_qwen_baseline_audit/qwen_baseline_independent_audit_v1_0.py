#!/usr/bin/env python3
"""Independent audit of the Qwen 3 8B vanilla-baseline outer-test predictions (v1.0).

Research-validation Gap 1. New code: it does NOT import the historical runner
(scripts/16_run_qwen_baseline_hardened.py), any historical auditor, or the
outer-test evaluator. The prompt *constants* (SYSTEM_INSTRUCTION, RESPONSE_SCHEMA,
PROMPT_VERSION) are loaded from the locked prompt module src/prompts/baseline_judge.py,
which is the "actual prompt source". The user-input formatter is re-implemented
here from that module's documented layout and cross-checked against the module's
own format_user_input.

Guarantees: no gold-label column is loaded (canonical parquet is read with an
explicit text-only column list); every historical file is opened read-only and
hashed before and after; outputs are written only inside this script's directory.

Usage (project root, .venv active):
    python experiments\\runs\\research_validation_v1_0\\gap1_qwen_baseline_audit\\qwen_baseline_independent_audit_v1_0.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import platform
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
BASE = ROOT / "experiments/runs/baseline/local_qwen3_8b"
CANONICAL = ROOT / "data/processed/memerag_ext_canonical.parquet"
ASSIGNMENTS = ROOT / "splits/memerag_ext_nested_assignments.parquet"
PROMPT_MODULE = ROOT / "src/prompts/baseline_judge.py"
EVAL_MANIFEST = ROOT / "experiments/runs/fajc_rag/outer_test_evaluation_v1_0/evaluation_manifest.json"
SPECIALIST = {v: ROOT / f"experiments/runs/fajc_rag/outer_test_verifiers_v1_2/local_qwen3_8b/{v}.jsonl" for v in ("ani", "con")}
HOSTED_RUNNER = ROOT / "scripts/16_run_baseline_live.py"

TEXT_COLUMNS = ["language", "query_id", "sentence_id", "query", "context_json", "sentence"]  # no gold columns
FOLDS = (0, 1, 2, 3, 4)
EXPECTED_ROWS = {0: 274, 1: 277, 2: 271, 3: 261, 4: 269}
LOCKED = {
    "canonical": "8ff748cee9d31600c4ac003b014c7e36d85d083c8300650c9a1c9b7ca3853ad1",
    "assignments": "a5691dcb56fc793bd6356c27ce766fdbc930456176771f20713e53ae45f39164",
    "prompt_module_recorded_by_audit_v5": "ed43178da303f20b2b5db66cb2f634b3807d0d02378fb412ab47c99a7037b85b",
}
EXPECT = {"judge_id": "local_qwen3_8b", "provider": "ollama", "model": "qwen3:8b", "model_id": "500a1f067a9f",
          "prompt_version": "baseline-factuality-v1", "seed": 42, "temperature": 0, "think": False,
          "tools_enabled": False, "web_search_enabled": False, "external_retrieval_enabled": False,
          "expected_api_cost_usd": 0.0}
OLLAMA_VERSION = "0.34.2"
GOLD_KEYS = {"gold_factuality", "gold_relevance", "gold_fine_grained_factuality", "gold_source",
             "raw_factuality_json", "raw_relevance_json", "raw_fine_grained_factuality_json", "router_target"}
BODY_SPEC = 'sha256(UTF-8 bytes of json.dumps(payload, ensure_ascii=False, separators=(",", ":")))'


# ---------------------------------------------------------------- helpers
def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_text(s: str) -> str:
    return sha_bytes(s.encode("utf-8"))


def sha_file(p: Path) -> str:
    return sha_bytes(p.read_bytes())


def parse_ts(s: str) -> datetime:
    return datetime.fromisoformat(s)


def all_keys(obj: Any) -> set[str]:
    out: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.add(str(k))
            out |= all_keys(v)
    elif isinstance(obj, list):
        for v in obj:
            out |= all_keys(v)
    return out


def write(path: Path, text: str) -> None:
    path = path.resolve()
    if not path.is_relative_to(OUT):
        raise RuntimeError(f"refusing to write outside {OUT}: {path}")
    path.write_text(text, encoding="utf-8", newline="\n")


def load_prompt_module():
    spec = importlib.util.spec_from_file_location("locked_baseline_prompt", PROMPT_MODULE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # required so pydantic can resolve postponed annotations
    spec.loader.exec_module(mod)  # module defines constants and a pydantic schema only
    return mod


def my_format_user_input(question: str, context_texts: list[str], candidate: str) -> str:
    """Independent re-implementation of the locked user-input layout."""
    lines = ["QUESTION", question.strip(), "", "CONTEXT"]
    for i, passage in enumerate(context_texts, 1):
        lines += [f"[Passage {i}]", passage.strip(), ""]
    lines += ["CANDIDATE ANSWER SENTENCE", candidate.strip(), "",
              "Evaluate the candidate answer sentence using the rules above."]
    return "\n".join(lines)


def body_sha(system: str, user: str, schema: dict) -> str:
    payload = {"model": "qwen3:8b",
               "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
               "stream": False, "think": False, "format": schema, "options": {"temperature": 0, "seed": 42}}
    return sha_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))


class Ledger:
    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []

    def add(self, cid: str, desc: str, passed: int, total: int, detail: Any = None) -> None:
        self.checks.append({"id": cid, "check": desc, "passed": passed, "total": total,
                            "status": "PASS" if passed == total else "FAIL", "detail": detail})

    @property
    def status(self) -> str:
        return "PASS" if all(c["status"] == "PASS" for c in self.checks) else "FAIL"


# ---------------------------------------------------------------- per-fold audit
def parse_log(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8", errors="replace")
    grab = lambda pat: [int(x) for x in re.findall(pat, text)]
    return {
        "sessions_already_completed": grab(r"Already-completed successful records:\s*(\d+)"),
        "remaining_at_session_start": grab(r"Remaining records:\s*(\d+)"),
        "successful_records_added": grab(r"Successful records added:\s*(\d+)"),
        "previously_successful_skipped": grab(r"Previously successful skipped:\s*(\d+)"),
        "failure_records_added": grab(r"Failure records added:\s*(\d+)"),
        "remaining_incomplete": grab(r"Remaining incomplete:\s*(\d+)"),
        "gold_columns_loaded_none_lines": len(re.findall(r"Gold-label columns loaded:\s*NONE", text)),
        "traceback_lines": len(re.findall(r"Traceback", text)),
        "sha256": sha_file(path),
    }


def audit_fold(k: int, canon: pd.DataFrame, fold_keys: set, pm, eval_hashes: dict) -> dict[str, Any]:
    L = Ledger()
    jpath, mpath, epath, lpath = (BASE / f"outer_fold_{k}.jsonl", BASE / f"outer_fold_{k}_manifest.json",
                                  BASE / f"outer_fold_{k}_environment.json", BASE / f"outer_fold_{k}_run.log")
    pre = {p.name: sha_file(p) for p in (jpath, mpath, epath, lpath)}
    rel = f"experiments/runs/baseline/local_qwen3_8b/{jpath.name}"
    L.add("A1", "JSONL SHA-256 equals the hash recorded by the outer-test evaluation manifest",
          int(eval_hashes.get(rel) == pre[jpath.name]), 1, {"jsonl_sha256": pre[jpath.name]})

    raw_lines = jpath.read_text(encoding="utf-8").splitlines()
    recs, bad_json = [], 0
    for line in raw_lines:
        if not line.strip():
            continue
        try:
            recs.append(json.loads(line))
        except json.JSONDecodeError:
            bad_json += 1
    n = len(recs)
    L.add("B1", "every line is valid JSON", n, n + bad_json)
    types = Counter((r.get("record_type"), r.get("status")) for r in recs)
    L.add("B2", "every record is record_type=baseline_judgment, status=success (no failure/event records exist)",
          types.get(("baseline_judgment", "success"), 0), n, {str(t): c for t, c in types.items()})
    gold_hits = [i for i, r in enumerate(recs) if all_keys(r) & GOLD_KEYS]
    L.add("B3", "no gold/router-label key anywhere in any record (recursive)", n - len(gold_hits), n, gold_hits[:10])

    # C. static configuration
    for fld, exp in EXPECT.items():
        L.add(f"C:{fld}", f"{fld} == {exp!r}", sum(r.get(fld) == exp for r in recs), n,
              dict(Counter(repr(r.get(fld)) for r in recs)))
    L.add("C:outer_fold", f"outer_fold == {k}", sum(r.get("outer_fold") == k for r in recs), n)
    has_ov = [r for r in recs if "ollama_version" in r]
    L.add("C:ollama_version", f"ollama_version == {OLLAMA_VERSION} where the field is present",
          sum(r["ollama_version"] == OLLAMA_VERSION for r in has_ov), len(has_ov),
          {"records_with_field": len(has_ov), "records_without_field": n - len(has_ov)})

    # D. identity
    typed = sum(isinstance(r.get("sentence_id"), int) and not isinstance(r.get("sentence_id"), bool)
                and isinstance(r.get("query_id"), str) and isinstance(r.get("language"), str) for r in recs)
    L.add("D1", "identity field types (sentence_id int, query_id str, language str)", typed, n)
    keys = [(str(r["language"]).upper(), r["query_id"], r["sentence_id"]) for r in recs]
    dup = n - len(set(keys))
    L.add("D2", "identity keys unique within fold", n - dup, n, {"duplicates": dup})
    missing, unexpected = fold_keys - set(keys), set(keys) - fold_keys
    L.add("D3", "identity set equals the frozen split's fold membership",
          int(not missing and not unexpected), 1,
          {"expected": len(fold_keys), "observed": len(set(keys)), "missing": sorted(missing)[:10], "unexpected": sorted(unexpected)[:10]})
    L.add("D4", f"record count == {EXPECTED_ROWS[k]}", int(n == EXPECTED_ROWS[k]), 1, n)

    # E-H. per-record provenance
    cidx = canon.set_index(["language", "query_id", "sentence_id"])
    c = Counter()
    whitespace_normalised = 0
    rebuilt_mismatch_examples: list[Any] = []
    for r, key in zip(recs, keys):
        inp = r.get("input") or {}
        row = cidx.loc[key]
        ctx = [e["text"] for e in json.loads(row["context_json"])]
        q, s = str(row["query"]), str(row["sentence"])
        if q != q.strip() or s != s.strip():
            whitespace_normalised += 1
        c["E_question"] += inp.get("question") == q.strip()
        c["E_candidate"] += inp.get("candidate_sentence") == s.strip()
        c["E_context"] += inp.get("context_texts") == ctx
        mine = my_format_user_input(q, ctx, s)
        c["F_formatter_agree"] += mine == pm.format_user_input(q.strip(), ctx, s.strip())
        rebuilt = pm.SYSTEM_INSTRUCTION + "\n\n" + mine
        ok = rebuilt == inp.get("exact_prompt")
        c["F_exact_prompt"] += ok
        if not ok and len(rebuilt_mismatch_examples) < 5:
            rebuilt_mismatch_examples.append(list(key))
        c["F_prompt_hash"] += sha_text(rebuilt) == inp.get("full_request_text_sha256")
        c["F_ctx_hash"] += [sha_text(t) for t in ctx] == inp.get("context_text_sha256")
        c["G_body_duplicated"] += body_sha(pm.SYSTEM_INSTRUCTION, rebuilt, pm.RESPONSE_SCHEMA) == inp.get("request_body_sha256")
        c["G_body_single_neg_control"] += body_sha(pm.SYSTEM_INSTRUCTION, mine, pm.RESPONSE_SCHEMA) == inp.get("request_body_sha256")
        c["G_spec_present"] += "request_body_sha256_spec" in inp
        c["G_spec_value"] += inp.get("request_body_sha256_spec", BODY_SPEC) == BODY_SPEC
        raw = r.get("raw_response") or {}
        msg = raw.get("message") or {}
        c["H_raw_model"] += raw.get("model") == "qwen3:8b"
        c["H_done"] += raw.get("done") is True
        c["H_done_reason_stop"] += raw.get("done_reason") == "stop"
        c["H_role"] += msg.get("role") == "assistant"
        try:
            content = json.loads(msg.get("content", ""))
            valid = (isinstance(content, dict) and set(content) == {"verdict", "rationale"}
                     and content["verdict"] in ("Supported", "Not Supported")
                     and isinstance(content["rationale"], str) and content["rationale"].strip() != "")
            c["H_schema"] += valid
            c["H_matches_stored"] += valid and content["verdict"] == r.get("verdict") and content["rationale"] == r.get("rationale")
        except (json.JSONDecodeError, TypeError):
            pass
        c["H_stored_verdict_allowed"] += r.get("verdict") in ("Supported", "Not Supported")
        u = r.get("usage") or {}
        c["H_usage_consistent"] += (u.get("prompt_eval_count") == raw.get("prompt_eval_count")
                                    and u.get("eval_count") == raw.get("eval_count")
                                    and u.get("total_duration_ns") == raw.get("total_duration"))
        c["K_attempts_1"] += r.get("attempts_used") == 1
        c["K_retry_errors_empty"] += r.get("retry_errors") == []
        lat = r.get("request_latency_seconds")
        c["I_latency_positive"] += isinstance(lat, (int, float)) and lat > 0
        c["I_latency_ge_model_duration"] += (isinstance(lat, (int, float)) and isinstance(raw.get("total_duration"), int)
                                             and lat + 1e-6 >= raw["total_duration"] / 1e9)
    for cid, desc in [
        ("E_question", "input.question == canonical query (stripped)"),
        ("E_candidate", "input.candidate_sentence == canonical sentence (stripped)"),
        ("E_context", "input.context_texts == canonical context passages (exact)"),
        ("F_formatter_agree", "independent formatter == locked module's format_user_input"),
        ("F_exact_prompt", "exact_prompt rebuilt from canonical text + locked prompt source matches byte-for-byte"),
        ("F_prompt_hash", "full_request_text_sha256 == SHA-256(rebuilt exact_prompt)"),
        ("F_ctx_hash", "context_text_sha256 == SHA-256 of each canonical passage"),
        ("G_body_duplicated", "request_body_sha256 reproduced by payload [system=SYSTEM_INSTRUCTION, user=SYSTEM_INSTRUCTION+user_input]"),
        ("G_spec_value", "request_body_sha256_spec (where present) equals the documented spec"),
        ("H_raw_model", "raw_response.model == qwen3:8b"),
        ("H_done", "raw_response.done is true"),
        ("H_role", "raw message role == assistant"),
        ("H_schema", "raw message content is valid JSON matching the locked schema {verdict enum, non-empty rationale}, no extra keys"),
        ("H_matches_stored", "raw content verdict and rationale == stored verdict and rationale"),
        ("H_stored_verdict_allowed", "stored verdict in {Supported, Not Supported}"),
        ("H_usage_consistent", "stored usage counts == raw response counts"),
        ("I_latency_positive", "request latency > 0"),
        ("I_latency_ge_model_duration", "client latency >= Ollama total_duration"),
        ("K_attempts_1", "attempts_used == 1"),
        ("K_retry_errors_empty", "retry_errors == []"),
    ]:
        L.add(cid, desc, c[cid], n, rebuilt_mismatch_examples if cid == "F_exact_prompt" else None)
    L.add("G_neg_control", "negative control: single-delivery payload [user=user_input only] does NOT reproduce any recorded body hash",
          n - c["G_body_single_neg_control"], n)

    # I. timing / sessions
    sessions: dict[str, list[datetime]] = {}
    order_ok, start_ok = 0, 0
    for r in recs:
        ts, rs = parse_ts(r["timestamp_utc"]), parse_ts(r["run_started_utc"])
        start_ok += rs <= ts
        sessions.setdefault(r["run_started_utc"], []).append(ts)
    for v in sessions.values():
        order_ok += all(a <= b for a, b in zip(v, v[1:]))
    L.add("I1", "run_started_utc <= timestamp_utc", start_ok, n)
    L.add("I2", "timestamps non-decreasing in file order within each run session", order_ok, len(sessions))
    sess_summary = [{"run_started_utc": s, "records": len(v), "first": min(v).isoformat(), "last": max(v).isoformat()}
                    for s, v in sorted(sessions.items())]

    # J. manifest / environment / log
    man, env, log = json.loads(mpath.read_text(encoding="utf-8")), json.loads(epath.read_text(encoding="utf-8")), parse_log(lpath)
    L.add("J1", "manifest status PASS, 0 failures, 0 remaining, unique total == rows",
          int(man.get("status") == "PASS" and man.get("failure_records_added") == 0
              and man.get("remaining_incomplete_records") == 0 and man.get("unique_successful_records_total") == n), 1,
          {k2: man.get(k2) for k2 in ("status", "successful_records_added", "skipped_existing_successes", "failure_records_added",
                                      "remaining_incomplete_records", "unique_successful_records_total")})
    L.add("J2", "manifest gold flags false and model identity matches",
          int(man.get("gold_columns_loaded") is False and man.get("gold_labels_sent_to_provider") is False
              and man.get("model_id") == EXPECT["model_id"] and man.get("ollama_version") == OLLAMA_VERSION), 1)
    L.add("J3", "environment: model/prompt/seed/temperature/think match; canonical and split hashes equal locked values",
          int(env.get("model") == "qwen3:8b" and env.get("model_id") == EXPECT["model_id"] and env.get("ollama_version") == OLLAMA_VERSION
              and env.get("prompt_version") == EXPECT["prompt_version"] and env.get("seed") == 42 and env.get("temperature") == 0
              and env.get("think") is False and env.get("canonical_sha256") == LOCKED["canonical"]
              and env.get("assignments_sha256") == LOCKED["assignments"]), 1)
    # J4 (revised in v1.0 after the first execution; see aggregate report "Audit-procedure revisions"):
    # the fold-0 environment file predates the gold-flag fields. Flags must be False where present; where
    # absent, the embargo must be affirmed by both the manifest (J2) and the run log (J6).
    flags = {f: env.get(f, "ABSENT") for f in ("gold_columns_loaded", "gold_labels_sent")}
    present_ok = all(v is False for v in flags.values() if v != "ABSENT")
    absent = [f for f, v in flags.items() if v == "ABSENT"]
    covered = (not absent) or (man.get("gold_columns_loaded") is False and log["gold_columns_loaded_none_lines"] >= 1)
    L.add("J4", "environment gold flags False where present; if absent, embargo affirmed by manifest and run log",
          int(present_ok and covered), 1, {"environment_flags": flags, "absent_fields_covered_by_manifest_and_log": covered})
    L.add("J5", "log: zero failure records added and zero remaining at end",
          int(log["failure_records_added"] and all(x == 0 for x in log["failure_records_added"])
              and log["remaining_incomplete"] and log["remaining_incomplete"][-1] == 0), 1,
          {"failure_records_added": log["failure_records_added"], "remaining_incomplete": log["remaining_incomplete"]})
    L.add("J6", "log: every session states 'Gold-label columns loaded: NONE'",
          int(log["gold_columns_loaded_none_lines"] >= max(1, len(log["remaining_at_session_start"]))), 1,
          {"sessions_started": len(log["remaining_at_session_start"]), "none_lines": log["gold_columns_loaded_none_lines"]})
    L.add("J7", "log/manifest/records agree: rows - already_completed_at_last_session == successful_records_added",
          int(bool(log["successful_records_added"]) and log["sessions_already_completed"] is not None
              and n - (log["sessions_already_completed"][-1] if log["sessions_already_completed"] else 0) == log["successful_records_added"][-1]), 1,
          {"already_completed_per_session": log["sessions_already_completed"], "successful_records_added": log["successful_records_added"]})
    L.add("J8", "number of distinct record sessions == number of log sessions",
          int(len(sessions) == max(1, len(log["remaining_at_session_start"]))), 1,
          {"record_sessions": len(sessions), "log_sessions": len(log["remaining_at_session_start"])})

    post = {p.name: sha_file(p) for p in (jpath, mpath, epath, lpath)}
    L.add("Z1", "historical files byte-identical before and after this audit", int(pre == post), 1)
    return {
        "fold": k, "status": L.status, "records": n, "checks_total": len(L.checks),
        "checks_failed": [c_["id"] for c_ in L.checks if c_["status"] == "FAIL"],
        "whitespace_stripped_question_or_sentence_records": whitespace_normalised,
        "run_sessions": sess_summary, "log": log, "file_sha256": pre,
        "environment_hardware": {"gpu_inventory": env.get("gpu_inventory"), "environment_timestamp_utc": env.get("timestamp_utc")},
        "checks": L.checks,
    }


# ---------------------------------------------------------------- historical fold-1 issues
def historical_issues(fold_results: dict[int, dict]) -> list[dict[str, Any]]:
    f1 = {c["id"]: c["status"] for c in fold_results[1]["checks"]}
    ok = lambda *ids: all(f1.get(i) == "PASS" for i in ids)
    rows = []
    for name in ("outer_fold_1_independent_audit.json", "outer_fold_1_independent_audit_v4.json",
                 "outer_fold_1_independent_audit_v5.json", "outer_fold_1_hash_forensic_audit.json"):
        a = json.loads((BASE / name).read_text(encoding="utf-8"))
        for ch in a.get("checks", []):
            if ch.get("status") != "FAIL":
                continue
            cname = ch.get("check") or ch.get("name")
            detail = json.dumps(ch.get("detail"), ensure_ascii=False)[:300]
            if cname == "required_output_fields":
                cls, ev = ("AUDITOR_DEFECT" if ok("F_exact_prompt", "F_prompt_hash", "G_body_duplicated") else "UNRESOLVED",
                           "Fields exist nested under record['input'] (exact_prompt, full_request_text_sha256, request_body_sha256); "
                           "this audit reproduces all of them (F_exact_prompt, F_prompt_hash, G_body_duplicated).")
            elif cname == "raw_response_schema":
                cls, ev = ("AUDITOR_DEFECT" if ok("H_schema", "H_matches_stored") else "UNRESOLVED",
                           "raw_response is the Ollama envelope; the verdict is JSON inside message.content and matches the "
                           "stored verdict/rationale for every record (H_schema, H_matches_stored).")
            elif cname in ("log_has_zero_failures", "log_has_zero_remaining") or str(cname).startswith("run_log:"):
                cls, ev = ("AUDITOR_DEFECT" if ok("J5", "J7") else "UNRESOLVED",
                           "The log states 'Failure records added: 0' and 'Remaining incomplete: 0' and its counts agree with "
                           "the records (J5, J7); the historical log-pattern check did not match these lines.")
            elif cname == "record_metadata_integrity" or str(cname).endswith(":provider"):
                cls, ev = ("AUDITOR_DEFECT" if ok("C:provider") else "UNRESOLVED",
                           "Auditor expected provider 'local' (the configs/experiment.yaml alias); records, manifest and "
                           "environment consistently say 'ollama' (C:provider).")
            elif cname == "manifest:status":
                cls, ev = ("AUDITOR_DEFECT" if ok("J1") else "UNRESOLVED",
                           "Auditor expected manifest status 'complete'; the runner's manifests use 'PASS' on all folds (J1).")
            elif cname == "exact_prompt_reconstruction":
                cls, ev = ("AUDITOR_DEFECT (cause of the auditor's expected value UNRESOLVED; auditor source not in repository)"
                           if ok("F_exact_prompt", "F_prompt_hash", "G_body_duplicated") else "UNRESOLVED",
                           "This audit rebuilds exact_prompt byte-for-byte from canonical text and the locked prompt module, and "
                           "the recorded hashes are SHA-256(exact_prompt) and the request-body hash (F_*, G_*). The historical "
                           "'actual' value equals the recorded hash; its 'expected' value matches neither convention.")
            else:
                cls, ev = "UNRESOLVED", "No mapping to an independent check."
            rows.append({"historical_report": name, "status": a.get("status"), "failed_check": cname,
                         "historical_detail": detail, "classification": cls, "independent_evidence": ev})
    return rows


# ---------------------------------------------------------------- prompt-delivery comparability
def delivery_comparability(pm, fold_results: dict[int, dict]) -> dict[str, Any]:
    baseline_dup = sum(next(c["passed"] for c in fr["checks"] if c["id"] == "G_body_duplicated") for fr in fold_results.values())
    baseline_n = sum(fr["records"] for fr in fold_results.values())
    spec = {"records": 0, "system_message_matches_frozen_specialist_instruction_sha256": 0, "user_text_excludes_instruction": 0,
            "user_text_starts_with_QUESTION": 0, "exact_prompt_is_instruction_plus_user": 0}
    frozen = {"ani": "b63625854a3d58244539689f18c72ecc0c444e6018f25499a999db2f3445462b",
              "con": "03136fe8aa89f55676c7758d65b313264f7326f5136c2e6ff421e75c0c1445d3"}
    for v, path in SPECIALIST.items():
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("record_type") != "fajc_outer_test_verifier_judgment" or r.get("status") != "success":
                continue
            inp = r.get("input") or {}
            si, ut = inp.get("system_instruction", ""), inp.get("user_text", "")
            first = si.splitlines()[0] if si else "\x00"
            spec["records"] += 1
            spec["system_message_matches_frozen_specialist_instruction_sha256"] += sha_text(si) == frozen[v]
            spec["user_text_excludes_instruction"] += bool(si) and si not in ut and first not in ut
            spec["user_text_starts_with_QUESTION"] += ut.startswith("QUESTION")
            spec["exact_prompt_is_instruction_plus_user"] += inp.get("exact_prompt") == si + "\n\n" + ut
    # Each counter is incremented exactly once per successful record; enforce the bound explicitly.
    bad = {k: v for k, v in spec.items() if not 0 <= v <= spec["records"]}
    if bad:
        raise RuntimeError(f"specialist evidence counter outside [0, records={spec['records']}]: {bad}")
    hosted_src = HOSTED_RUNNER.read_text(encoding="utf-8")
    return {
        "qwen_vanilla_baseline": {
            "delivery": "messages=[system: SYSTEM_INSTRUCTION, user: SYSTEM_INSTRUCTION + '\\n\\n' + user_input] (instruction delivered twice)",
            "evidence": f"recorded request_body_sha256 reproduced with the duplicated payload for {baseline_dup}/{baseline_n} records; "
                        "the single-delivery payload reproduces none (negative control G_neg_control)",
        },
        "qwen_specialists_outer_test": {
            "delivery": "messages=[system: specialist instruction, user: user_text] (instruction delivered once)",
            "evidence_counts": spec,
            "code_reference": "scripts/33_run_fajc_verifier_development.py::call_qwen; fajc_heldout_verifier_runner_v1_2.py (local_qwen3_8b branch)",
        },
        "hosted_judges_for_reference": {
            "baseline": "single user message: SYSTEM_INSTRUCTION + '\\n\\n' + prompt (scripts/16_run_baseline_live.py)",
            "single_user_message_pattern_present_in_hosted_runner": '"content": SYSTEM_INSTRUCTION + "\\n\\n" + prompt' in hosted_src,
        },
        "classification": "COMPARABILITY LIMITATION (unresolved by audit). For Qwen 3 8B, the vanilla-vs-FAJC-RAG contrast also changes "
                          "prompt packaging (instruction twice vs once). The audit confirms what was sent; it cannot estimate the effect. "
                          "A development-rows-only A/B diagnostic is required to characterise it.",
    }


# ---------------------------------------------------------------- report writers
def fold_md(fr: dict[str, Any]) -> str:
    L = [f"# Qwen 3 8B baseline — independent audit, outer fold {fr['fold']}\n",
         f"**Status: {fr['status']}** — {fr['checks_total'] - len(fr['checks_failed'])}/{fr['checks_total']} checks passed; "
         f"{fr['records']} records.\n",
         f"Records whose canonical question or sentence carried leading/trailing whitespace stripped by the runner: "
         f"{fr['whitespace_stripped_question_or_sentence_records']}.\n",
         "## Run sessions\n", "| run_started_utc | records | first | last |", "|---|---:|---|---|"]
    L += [f"| {s['run_started_utc']} | {s['records']} | {s['first']} | {s['last']} |" for s in fr["run_sessions"]]
    L += ["", "## Checks\n", "| id | check | passed / total | status |", "|---|---|---:|---|"]
    L += [f"| {c['id']} | {c['check']} | {c['passed']} / {c['total']} | {c['status']} |" for c in fr["checks"]]
    L += ["", "## File hashes (SHA-256, unchanged by this audit)\n"] + [f"- `{k}`: `{v}`" for k, v in fr["file_sha256"].items()]
    return "\n".join(L) + "\n"


def aggregate_md(agg: dict[str, Any]) -> str:
    L = ["# Qwen 3 8B vanilla baseline — independent audit v1.0 (aggregate)\n",
         f"Generated {agg['created_utc']} by `{agg['script']}` (SHA-256 `{agg['script_sha256']}`). "
         "New code; no historical auditor, runner or evaluator was imported. No gold-label column was loaded.\n",
         f"**Overall status: {agg['status']}** — {agg['records_total']} records across 5 folds.\n",
         "| Fold | Records | Checks passed | Status | Sessions | Whitespace-stripped inputs |", "|---|---:|---:|---|---:|---:|"]
    for fr in agg["folds"]:
        L.append(f"| {fr['fold']} | {fr['records']} | {fr['checks_total'] - len(fr['checks_failed'])}/{fr['checks_total']} | "
                 f"{fr['status']} | {len(fr['run_sessions'])} | {fr['whitespace_stripped_question_or_sentence_records']} |")
    L += ["", "## What was verified independently\n",
          "- Identity: every record's (language, query_id, sentence_id) is unique and the per-fold sets equal the frozen split.",
          "- Inputs: question, candidate and the five passages equal the canonical parquet text (after the runner's documented strip).",
          "- Prompt: `exact_prompt` rebuilt byte-for-byte from canonical text and the locked prompt module (formatter re-implemented and cross-checked).",
          "- Hashes: prompt hash, per-passage context hashes and the full request-body hash all reproduce.",
          "- Responses: each raw Ollama response is complete (`done`), from `qwen3:8b`, schema-valid, and identical to the stored verdict and rationale.",
          "- Configuration: model, model_id, Ollama version, prompt version, seed, temperature, think=false, tools off, $0 cost.",
          "- History: no failure or event records; attempts_used=1 and empty retry_errors everywhere; manifests, environment files and logs agree with the records.",
          "- Immutability: every historical file was byte-identical before and after the audit.", "",
          "## Historical fold-1 audit failures\n",
          "The original reports are preserved unmodified. Their failed checks are classified against this audit's independent evidence:\n",
          "| Historical report | Failed check | Classification | Independent evidence |", "|---|---|---|---|"]
    for h in agg["historical_issues"]:
        L.append(f"| `{h['historical_report']}` ({h['status']}) | `{h['failed_check']}` | {h['classification']} | {h['independent_evidence']} |")
    d = agg["prompt_delivery_comparability"]
    sp = d["qwen_specialists_outer_test"]["evidence_counts"]
    L += ["", "## Prompt-delivery comparability limitation\n",
          f"- **Qwen vanilla baseline:** {d['qwen_vanilla_baseline']['delivery']}. Evidence: {d['qwen_vanilla_baseline']['evidence']}.",
          f"- **Qwen specialists (outer test):** {d['qwen_specialists_outer_test']['delivery']}. Evidence over {sp['records']} successful records: "
          f"system message equals the frozen specialist instruction (SHA-256 match) in {sp['system_message_matches_frozen_specialist_instruction_sha256']}; user text excludes the instruction in "
          f"{sp['user_text_excludes_instruction']}; user text starts with 'QUESTION' in {sp['user_text_starts_with_QUESTION']}.",
          f"- **Hosted judges (reference):** {d['hosted_judges_for_reference']['baseline']}.",
          f"- **Classification:** {d['classification']}", "",
          "## Audit-procedure revisions\n",
          "- **J4 (environment gold flags), revised after the first execution.** The first run of this audit reported fold 0 as FAIL on J4 "
          "because `outer_fold_0_environment.json` has no `gold_columns_loaded`/`gold_labels_sent` fields: it was written by the earlier "
          "fold-0 runner, whose environment schema predates them. The fields were absent, not true. The check now requires the flags to be "
          "False where present and, where absent, requires the embargo to be affirmed by both the manifest (J2) and the run log (J6). "
          "For fold 0 the manifest records `gold_columns_loaded: false` and the log states 'Gold-label columns loaded: NONE', "
          "'Gold labels loaded: NO' and 'Gold labels sent: NO'. No other pass/fail check was changed.",
          "- **Prompt-delivery comparability evidence (specialist records), corrected after an intermediate execution.** An earlier version "
          "of the specialist-side evidence compared each stored specialist `system_instruction` against the first line of the *vanilla "
          "baseline* `SYSTEM_INSTRUCTION`. The specialist ANI/CON instructions are different texts, so that comparison was invalid and produced "
          "an incorrect intermediate count of 0 of 587 records for 'system message is the instruction'. The 'user text excludes the "
          "instruction' count was computed against the same wrong reference. The corrected check compares the SHA-256 of each stored specialist "
          "`system_instruction` with the frozen ANI (`b63625854a3d…462b`) or CON (`03136fe8aa89…45d3`) instruction hash, and tests the user "
          "text against that record's own stored instruction. The counter was renamed from `system_message_is_instruction` to "
          "`system_message_matches_frozen_specialist_instruction_sha256`. This evidence feeds only the descriptive prompt-delivery section, not "
          "any of the 54 per-fold pass/fail checks. The incorrect intermediate report was overwritten by the corrected run and was never "
          "accepted.", "",
          "## Remaining limitations (not resolvable from artifacts)\n",
          "- Fold 0's environment file lacks the gold-flag fields present for folds 1–4 (see J4 above).",
          "- The historical auditor source code (v2, v4, v5, forensic v6.1) is not in the repository, so the reason v5 computed its expected hash cannot be determined.",
          "- Raw-response metadata (model, timings, token counts) is self-reported by the runner; there is no signature proving the responses came from the stated Ollama instance.",
          "- Fold 4 ran in three sessions; the log shows restarts but no stated reason. An interrupted in-flight request would leave no failure record, so retry history before a restart cannot be fully reconstructed.",
          "- The runner script tracked in Git (commit 7681d79) was committed after the runs; there is no recorded runner hash tying that exact file to the runs. The prompt module hash equals the value recorded by historical audit v5, and every request body reproduces from it.",
          ""]
    return "\n".join(L)


def main() -> int:
    pm = load_prompt_module()
    pm_sha = sha_file(PROMPT_MODULE)
    canon_sha, assign_sha = sha_file(CANONICAL), sha_file(ASSIGNMENTS)
    if canon_sha != LOCKED["canonical"] or assign_sha != LOCKED["assignments"]:
        raise RuntimeError("canonical/assignments hash drift")
    canon = pd.read_parquet(CANONICAL, columns=TEXT_COLUMNS)
    canon["language"] = canon["language"].astype(str).str.upper()
    canon["sentence_id"] = canon["sentence_id"].astype(int)
    assign = pd.read_parquet(ASSIGNMENTS, columns=["language", "query_id", "outer_fold"])
    assign["language"] = assign["language"].astype(str).str.upper()
    pop = canon.merge(assign, on=["language", "query_id"], how="left", validate="many_to_one")
    eval_hashes = json.loads(EVAL_MANIFEST.read_text(encoding="utf-8"))["input_sha256"]

    folds = {}
    for k in FOLDS:
        fk = set(map(tuple, pop.loc[pop["outer_fold"] == k, ["language", "query_id", "sentence_id"]].itertuples(index=False, name=None)))
        folds[k] = audit_fold(k, canon, fk, pm, eval_hashes)
        write(OUT / f"fold_{k}_audit.json", json.dumps(folds[k], indent=2, ensure_ascii=False, default=str) + "\n")
        write(OUT / f"fold_{k}_audit.md", fold_md(folds[k]))

    me = Path(__file__).resolve()
    agg = {
        "audit": "qwen_baseline_independent_audit_v1_0", "created_utc": datetime.now(timezone.utc).isoformat(),
        "script": str(me.relative_to(ROOT)).replace("\\", "/"), "script_sha256": sha_file(me),
        "status": "PASS" if all(f["status"] == "PASS" for f in folds.values()) else "FAIL",
        "records_total": sum(f["records"] for f in folds.values()),
        "prompt_module": {"path": "src/prompts/baseline_judge.py", "sha256": pm_sha,
                          "equals_value_recorded_by_historical_audit_v5": pm_sha == LOCKED["prompt_module_recorded_by_audit_v5"]},
        "inputs_sha256": {"canonical": canon_sha, "assignments": assign_sha},
        "gold_label_columns_loaded": False, "historical_files_modified": False,
        "environment": {"python": sys.version.split()[0], "pandas": pd.__version__, "platform": platform.platform()},
        "folds": [{k2: v for k2, v in f.items() if k2 != "checks"} for f in folds.values()],
        "historical_issues": historical_issues(folds),
        "prompt_delivery_comparability": delivery_comparability(pm, folds),
    }
    write(OUT / "aggregate_audit.json", json.dumps(agg, indent=2, ensure_ascii=False, default=str) + "\n")
    write(OUT / "aggregate_audit.md", aggregate_md(agg))
    print(f"Overall: {agg['status']}  records={agg['records_total']}")
    for f in agg["folds"]:
        print(f"  fold {f['fold']}: {f['status']}  {f['checks_total'] - len(f['checks_failed'])}/{f['checks_total']}  failed={f['checks_failed']}")
    print(f"  prompt module sha matches v5 record: {agg['prompt_module']['equals_value_recorded_by_historical_audit_v5']}")
    print(f"  historical issues classified: {Counter(h['classification'].split(' ')[0] for h in agg['historical_issues'])}")
    return 0 if agg["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
