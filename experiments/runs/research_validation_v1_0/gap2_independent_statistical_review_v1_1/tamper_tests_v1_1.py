#!/usr/bin/env python
"""Negative (tamper) tests for the v1.1 freeze verification.

Loads independent_review_v1_1.py as a module (its main() is not executed), points individual paths at
MODIFIED COPIES created in a scratch directory outside the repository, and checks that freeze_problems()
reports each tampering. Hash-only: no data file is parsed and no label value is read. Nothing in the
repository is modified; the only repository write is tamper_test_report.json in this directory.

Usage: python -I tamper_tests_v1_1.py <scratch_dir_outside_repo>
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SCRATCH = Path(sys.argv[1]).resolve()
if SCRATCH.is_relative_to(HERE.parents[3]):
    sys.exit("scratch directory must be outside the repository")
SCRATCH.mkdir(parents=True, exist_ok=True)

spec = importlib.util.spec_from_file_location("ir11", HERE / "independent_review_v1_1.py")
M = importlib.util.module_from_spec(spec)
sys.modules["ir11"] = M
spec.loader.exec_module(M)


def tampered_copy(src: Path, name: str, mutate) -> Path:
    dst = SCRATCH / name
    shutil.copyfile(src, dst)
    data = dst.read_bytes()
    dst.write_bytes(mutate(data))
    return dst


def run(label: str, expect_fragment: str | None, **patch) -> dict:
    manifest = patch.pop("_manifest", M.FREEZE_PATH)
    saved = {k: getattr(M, k) for k in patch}
    try:
        for k, v in patch.items():
            setattr(M, k, v)
        probs = M.freeze_problems(manifest)
    finally:
        for k, v in saved.items():
            setattr(M, k, v)
    if expect_fragment is None:
        ok = probs == []
    else:
        ok = bool(probs) and any(expect_fragment in p for p in probs)
    return {"test": label, "expected": "verified" if expect_fragment is None else f"refuse ({expect_fragment})",
            "status": "PASS" if ok else "FAIL", "n_problems": len(probs), "problems": probs[:4]}


append = lambda b: b + b"\n"
results = [run("T0 untampered freeze verifies", None)]
results.append(run("T1 script modified", "script_sha256",
                   SCRIPT_PATH=tampered_copy(M.SCRIPT_PATH, "script.py", lambda b: b + b"\n# tamper\n")))
results.append(run("T2 protocol modified", "protocol_sha256",
                   PROTOCOL_PATH=tampered_copy(M.PROTOCOL_PATH, "protocol.md", append)))
results.append(run("T3 self-test report modified", "selftest_report_sha256",
                   SELFTEST_PATH=tampered_copy(M.SELFTEST_PATH, "selftest.json", append)))
results.append(run("T4 preflight report identity hash altered", "preflight_report_sha256",
                   PREFLIGHT_PATH=tampered_copy(M.PREFLIGHT_PATH, "preflight.json",
                                                lambda b: b.replace(b"cc689c151fb69d8f", b"dd689c151fb69d8f", 1))))

man = json.loads(M.FREEZE_PATH.read_text(encoding="utf-8"))
m5 = dict(man, identity_table_sha256="0" * 64)
p5 = SCRATCH / "manifest_identity.json"; p5.write_text(json.dumps(m5), encoding="utf-8")
results.append(run("T5 manifest identity hash altered", "identity hash", _manifest=p5))

m6 = json.loads(json.dumps(man)); first = sorted(m6["source_input_sha256"])[0]; del m6["source_input_sha256"][first]
p6 = SCRATCH / "manifest_missing_input.json"; p6.write_text(json.dumps(m6), encoding="utf-8")
results.append(run("T6 manifest missing one source input", "source input set differs", _manifest=p6))

results.append(run("T7 v1.0 freeze manifest modified", "v1.0 freeze manifest sha256",
                   V10_FREEZE_PATH=tampered_copy(M.V10_FREEZE_PATH, "v10_manifest.json", append)))

real_inputs = M.source_inputs()
for label, rel in (("T8 baseline JSONL modified (1 byte appended)", "experiments/runs/baseline/groq_gpt_oss_120b/outer_fold_3.jsonl"),
                   ("T9 specialist JSONL modified (1 byte appended)", "experiments/runs/fajc_rag/outer_test_verifiers_v1_2/gemini_3_5_flash_lite/con.jsonl"),
                   ("T10 canonical parquet modified (1 byte appended)", "data/processed/memerag_ext_canonical.parquet"),
                   ("T11 routing parquet modified (1 byte appended)", "experiments/runs/fajc_rag/outer_test_routing_v1_2/outer_test_routing.parquet")):
    swapped = dict(real_inputs)
    swapped[rel] = tampered_copy(real_inputs[rel], Path(rel).name + ".tampered", append)
    results.append(run(label, f"source input {rel}", source_inputs=lambda s=swapped: s))

report = {"created_utc": datetime.now(timezone.utc).isoformat(), "script_under_test_sha256": M.sha256_file(M.SCRIPT_PATH),
          "freeze_manifest_sha256": M.sha256_file(M.FREEZE_PATH), "scratch_dir_outside_repo": True,
          "label_values_read": False, "n_tests": len(results),
          "n_failed": sum(r["status"] == "FAIL" for r in results),
          "status": "PASS" if all(r["status"] == "PASS" for r in results) else "FAIL", "tests": results}
(HERE / "tamper_test_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
for r in results:
    print(f'{r["status"]}  {r["test"]}  -> {r["n_problems"]} problem(s)')
print("OVERALL", report["status"])
