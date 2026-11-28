#!/usr/bin/env python
"""Generate independent_review_v1_1.py from the frozen v1.0 script by exact, count-checked replacements.

Only freeze-verification, path and mode plumbing change. Every statistical routine, estimand, seed,
B value, metric definition and tolerance is left byte-identical (verified afterwards by AST comparison).
Reads the v1.0 script read-only; writes only into this directory.
"""
from __future__ import annotations

import difflib
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
V10 = HERE.parent / "gap2_independent_statistical_review" / "independent_review_v1_0.py"
V10_SHA = "219a02975025ea8bdf4efd4a3517eb74f8d185306781cbd0f54018ea186eb7ec"
OUT = HERE / "independent_review_v1_1.py"
DIFF = HERE / "v1_0_to_v1_1.diff"

src = V10.read_bytes()
if hashlib.sha256(src).hexdigest() != V10_SHA:
    sys.exit("v1.0 script hash mismatch; refusing")
text = src.decode("utf-8")


def rep(old: str, new: str, count: int = 1) -> None:
    global text
    n = text.count(old)
    if n != count:
        sys.exit(f"expected {count} occurrence(s), found {n}: {old[:80]!r}")
    text = text.replace(old, new)


# 1. Docstring / identity
rep('"""Independent statistical review v1.0 of the FAJC-RAG outer-test evaluation.',
    '"""Independent statistical review v1.1 of the FAJC-RAG outer-test evaluation.\n\n'
    'v1.1 changes ONLY freeze verification and file plumbing relative to the frozen v1.0 script\n'
    '(SHA-256 219a02975025ea8bdf4efd4a3517eb74f8d185306781cbd0f54018ea186eb7ec). It re-uses the frozen v1.0\n'
    'structural preflight report (no further gold-label access) and locks script, protocol, self-test report,\n'
    'preflight report, identity-table hash and every source input by SHA-256. All statistics are unchanged.')
rep('  --preflight  structural validation of real inputs; computes NO metric and NO\n'
    '               prediction-vs-gold comparison.',
    '  --preflight  DISABLED in v1.1 (the frozen v1.0 preflight report is reused, read-only).\n'
    '  --verify-freeze  hash-only verification of the v1.1 freeze (no data parsing, no labels).')
rep('  --freeze     writes freeze_manifest.json (hashes of script + protocol).',
    '  --freeze     writes freeze_manifest_v1_1.json (script, protocol, self-test, preflight,\n'
    '               identity-table and source-input hashes).')

# 2. Paths: v1.1 files in this directory; frozen v1.0 preflight reused read-only
rep('PROTOCOL_PATH = OUT_DIR / "validation_protocol.md"\n'
    'FREEZE_PATH = OUT_DIR / "freeze_manifest.json"\n'
    'PREFLIGHT_PATH = OUT_DIR / "preflight_report.json"\n',
    'PROTOCOL_PATH = OUT_DIR / "validation_protocol_v1_1.md"\n'
    'FREEZE_PATH = OUT_DIR / "freeze_manifest_v1_1.json"\n'
    'SELFTEST_PATH = OUT_DIR / "selftest_report_v1_1.json"\n'
    '# v1.1: the structural preflight is NOT re-run (no further gold-label access). The frozen v1.0\n'
    '# preflight report is reused read-only and locked by hash, together with the v1.0 freeze anchors.\n'
    'V10_DIR = OUT_DIR.parent / "gap2_independent_statistical_review"\n'
    'PREFLIGHT_PATH = V10_DIR / "preflight_report.json"\n'
    'V10_FREEZE_PATH = V10_DIR / "freeze_manifest.json"\n'
    'DEVIATION_RECORD = V10_DIR / "PROCEDURAL_DEVIATION_001_gold_label_access.md"\n'
    'V10_SCRIPT_SHA256 = "219a02975025ea8bdf4efd4a3517eb74f8d185306781cbd0f54018ea186eb7ec"\n'
    'V10_FREEZE_SHA256 = "9dde0e52a3cb988fee89c73deea672c04923fb95a4f39183c1412d23725c6bf4"\n'
    'V10_PREFLIGHT_SHA256 = "b627db418b6a3bc58fd76cd1f881197b0f35527c76d58f1172136960ad9777c7"\n'
    'V10_IDENTITY_SHA256 = "cc689c151fb69d8fe8a19ecb812e7f138939dfbde0133e31bc4ffe98608aaf6c"\n')
rep('OUT_DIR / "selftest_report.json"', 'SELFTEST_PATH', count=4)

# 3. Strengthened freeze verification + freeze writer (replaces v1.0 freeze_ok and do_freeze)
start = text.index("def freeze_ok(")
end = text.index("# --------------------------------------------------------------------------------------\n# Main")
new_freeze = r'''def source_inputs() -> dict:
    """Every input file read by build_identity() at --run time, plus the contract documents."""
    files = [CANONICAL, ASSIGN, ROUTING, ROUTING_MANIFEST, ROUTING_AUDIT, NLI_AUDIT, ANI_AUDIT, CON_AUDIT,
             CONTRACT_JSON, CONTRACT_MD, CONTRACT_ERRATUM]
    files += [BASELINE_DIR / j / f"outer_fold_{k}.jsonl" for j in JUDGES for k in FOLDS]
    files += [VERIFIER_DIR / j / SPEC[r]["file"] for j in JUDGES for r in SPEC]
    return {p.relative_to(ROOT).as_posix(): p for p in files}


def freeze_problems(path: Path = FREEZE_PATH, check_inputs: bool = True) -> list:
    """Hash-only verification. Parses JSON reports and manifests; never reads a data file's contents
    beyond hashing its bytes. Returns a list of problems (empty = verified)."""
    if not path.exists():
        return [f"freeze manifest missing: {path}"]
    man = json.loads(path.read_text(encoding="utf-8"))
    probs = []

    def chk(label, actual, expected):
        if actual is None or expected is None or actual != expected:
            probs.append(f"{label}: expected {expected}, found {actual}")

    h = lambda p: sha256_file(p) if p.exists() else None
    chk("script_sha256", h(SCRIPT_PATH), man.get("script_sha256"))
    chk("protocol_sha256", h(PROTOCOL_PATH), man.get("protocol_sha256"))
    chk("selftest_report_sha256", h(SELFTEST_PATH), man.get("selftest_report_sha256"))
    chk("preflight_report_sha256", h(PREFLIGHT_PATH), man.get("preflight_report_sha256"))
    chk("preflight_report_sha256 == frozen v1.0 value", man.get("preflight_report_sha256"), V10_PREFLIGHT_SHA256)
    chk("v1.0 freeze manifest sha256", h(V10_FREEZE_PATH), V10_FREEZE_SHA256)
    if SELFTEST_PATH.exists():
        st = json.loads(SELFTEST_PATH.read_text(encoding="utf-8"))
        chk("selftest status", st.get("status"), "PASS")
        chk("selftest produced by this script", st.get("script_sha256"), h(SCRIPT_PATH))
    if PREFLIGHT_PATH.exists():
        pf = json.loads(PREFLIGHT_PATH.read_text(encoding="utf-8"))
        chk("preflight status", pf.get("status"), "PASS")
        chk("preflight produced by frozen v1.0 script", pf.get("script_sha256"), V10_SCRIPT_SHA256)
        chk("identity hash: preflight vs v1.1 manifest", pf.get("structural_facts", {}).get("identity_table_sha256"),
            man.get("identity_table_sha256"))
    if V10_FREEZE_PATH.exists():
        v10 = json.loads(V10_FREEZE_PATH.read_text(encoding="utf-8"))
        chk("v1.0 manifest preflight hash anchor", v10.get("preflight_report_sha256"), V10_PREFLIGHT_SHA256)
        chk("v1.0 manifest identity hash anchor", v10.get("identity_table_sha256_from_preflight"), V10_IDENTITY_SHA256)
    chk("identity hash: v1.1 manifest vs frozen v1.0 value", man.get("identity_table_sha256"), V10_IDENTITY_SHA256)
    if check_inputs:
        recorded = man.get("source_input_sha256") or {}
        expected = source_inputs()
        if set(recorded) != set(expected):
            probs.append(f"source input set differs: missing={sorted(set(expected) - set(recorded))}, "
                         f"extra={sorted(set(recorded) - set(expected))}")
        for rel, p in expected.items():
            chk(f"source input {rel}", h(p), recorded.get(rel))
    return probs


def freeze_ok(path: Path = FREEZE_PATH) -> tuple[bool, str]:
    probs = freeze_problems(path)
    return (not probs), ("ok" if not probs else "; ".join(probs[:8]))


def do_freeze() -> dict:
    for p in (PROTOCOL_PATH, SELFTEST_PATH, PREFLIGHT_PATH, V10_FREEZE_PATH):
        if not p.exists():
            raise SystemExit(f"cannot freeze: {p.name} missing")
    st = json.loads(SELFTEST_PATH.read_text(encoding="utf-8"))
    pf = json.loads(PREFLIGHT_PATH.read_text(encoding="utf-8"))
    if st.get("status") != "PASS" or st.get("script_sha256") != sha256_file(SCRIPT_PATH):
        raise SystemExit("cannot freeze: v1.1 selftest not PASS or not produced by this script")
    if pf.get("status") != "PASS" or sha256_file(PREFLIGHT_PATH) != V10_PREFLIGHT_SHA256:
        raise SystemExit("cannot freeze: frozen v1.0 preflight report missing, not PASS, or altered")
    if pf["structural_facts"]["identity_table_sha256"] != V10_IDENTITY_SHA256:
        raise SystemExit("cannot freeze: preflight identity hash differs from the frozen v1.0 value")
    if sha256_file(V10_FREEZE_PATH) != V10_FREEZE_SHA256:
        raise SystemExit("cannot freeze: v1.0 freeze manifest altered")
    man = {
        "review_id": "INDEPENDENT_STATISTICAL_REVIEW_V1_1",
        "supersedes_for_execution": "INDEPENDENT_STATISTICAL_REVIEW_V1_0 (retained unchanged)",
        "frozen_utc": utc_now(),
        "script": SCRIPT_PATH.name, "script_sha256": sha256_file(SCRIPT_PATH),
        "protocol": PROTOCOL_PATH.name, "protocol_sha256": sha256_file(PROTOCOL_PATH),
        "selftest_report": SELFTEST_PATH.name, "selftest_report_sha256": sha256_file(SELFTEST_PATH),
        "preflight_report": PREFLIGHT_PATH.relative_to(ROOT).as_posix(), "preflight_report_sha256": sha256_file(PREFLIGHT_PATH),
        "identity_table_sha256": pf["structural_facts"]["identity_table_sha256"],
        "v1_0_anchors": {"script_sha256": V10_SCRIPT_SHA256, "freeze_manifest_sha256": V10_FREEZE_SHA256,
                         "preflight_report_sha256": V10_PREFLIGHT_SHA256, "identity_table_sha256": V10_IDENTITY_SHA256},
        "source_input_sha256": {rel: sha256_file(p) for rel, p in source_inputs().items()},
        "deviation_record": DEVIATION_RECORD.relative_to(ROOT).as_posix(),
        "deviation_record_sha256": sha256_file(DEVIATION_RECORD) if DEVIATION_RECORD.exists() else None,
        "environment": env_versions(),
        "statements": {
            "no_metric_computed_on_real_data": True,
            "no_prediction_vs_gold_comparison_on_real_data": True,
            "no_existing_evaluation_result_read": True,
            "structural_preflight_not_rerun_in_v1_1": True,
            "v1_1_preparation_read_no_label_values": "source inputs were hashed as raw bytes only; no data file was parsed",
            "statistics_unchanged_from_v1_0": "estimands, bootstrap, permutation, clustering, Holm, seeds, B, metric "
                                               "definitions and tolerances are byte-identical to v1.0",
            "prior_deviation": "PROCEDURAL_DEVIATION_001 (v1.0 preflight gold-label access), accepted by user",
        },
    }
    write_json(FREEZE_PATH, man)
    return man


'''
text = text[:start] + new_freeze + text[end:]

# 4. Modes: disable preflight; add --verify-freeze; strengthen the --run identity check
rep('    g.add_argument("--freeze", action="store_true")\n',
    '    g.add_argument("--freeze", action="store_true")\n'
    '    g.add_argument("--verify-freeze", action="store_true", help="hash-only freeze verification")\n')
rep('    if a.preflight:\n',
    '    if a.preflight:\n'
    '        raise SystemExit("REFUSED: v1.1 does not re-run the structural preflight (no further gold-label access); "\n'
    '                         "it reuses the frozen v1.0 preflight report, locked by SHA-256.")\n')
rep('    ok, why = freeze_ok()\n',
    '    if a.verify_freeze:\n'
    '        probs = freeze_problems()\n'
    '        print(json.dumps({"freeze_verified": not probs, "n_problems": len(probs), "problems": probs}, indent=2))\n'
    '        return 0 if not probs else 1\n\n'
    '    ok, why = freeze_ok()\n')
rep('        if facts["identity_table_sha256"] != pf["structural_facts"]["identity_table_sha256"]:\n'
    '            raise SystemExit("REFUSED: identity table differs from the frozen preflight")\n',
    '        man = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))\n'
    '        if not (facts["identity_table_sha256"] == pf["structural_facts"]["identity_table_sha256"]\n'
    '                == man["identity_table_sha256"] == V10_IDENTITY_SHA256):\n'
    '            raise SystemExit("REFUSED: rebuilt identity table differs from the frozen identity hash")\n')

OUT.write_text(text, encoding="utf-8", newline="\n")
DIFF.write_text("".join(difflib.unified_diff(src.decode("utf-8").splitlines(True), text.splitlines(True),
                                             "independent_review_v1_0.py", "independent_review_v1_1.py")),
                encoding="utf-8", newline="\n")
print("wrote", OUT.name, hashlib.sha256(OUT.read_bytes()).hexdigest())
