from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

try:
    import pyarrow.parquet as pq
except Exception as exc:
    print("ERROR: pyarrow is required to inspect parquet metadata:", repr(exc))
    sys.exit(2)

ROOT = Path.cwd()
CANONICAL = ROOT / "data/processed/memerag_ext_canonical.parquet"
QUERY_INDEX = ROOT / "data/processed/memerag_ext_query_index.parquet"
ASSIGNMENTS = ROOT / "splits/memerag_ext_nested_assignments.parquet"
SPLIT_MANIFEST = ROOT / "splits/memerag_ext_nested_manifest.json"
DEV = ROOT / "experiments/runs/fajc_rag/development/fajc_development_calibration.parquet"
NLI_FEATURE_MANIFEST = ROOT / "experiments/runs/fajc_rag/router_v1_2_nli/nli_feature_manifest.json"
CAL_AUDIT = ROOT / "experiments/runs/fajc_rag/router_v1_2_nli_calibration_policy/nli_router_calibration_independent_audit.json"
POLICY_ROOT = ROOT / "experiments/runs/fajc_rag/router_v1_2_nli_calibration_policy"
BASELINE_ROOT = ROOT / "experiments/runs/baseline"
EXPECTED_DEV_SHA = "a9269f7d7071dd3ee3b3d7e919d29d7ff8df6e18f8db435629ce8c64f9714511"

issues: list[str] = []


def check(ok: bool, label: str) -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
    if not ok:
        issues.append(label)


def normalize_key_part(value) -> str:
    """Normalize a fold/query/sentence identifier consistently across parquet and JSONL."""
    if value is None:
        return ""
    text = str(value).strip()
    if text.endswith(".0") and text[:-2].lstrip("-").isdigit():
        text = text[:-2]
    return text


def make_key(fold, query_id, sentence_id) -> tuple[str, str, str]:
    """Build a stable identity key for canonical baseline judgment records."""
    return (
        normalize_key_part(fold),
        normalize_key_part(query_id),
        normalize_key_part(sentence_id),
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def print_json_metadata(path: Path, label: str, interesting_only: bool = False):
    print(f"\n--- {label}: {path} ---")
    if not path.exists():
        check(False, f"{label} exists")
        return None
    check(True, f"{label} exists")
    try:
        obj = load_json(path)
    except Exception as exc:
        check(False, f"{label} parses as JSON ({exc})")
        return None
    check(True, f"{label} parses as JSON")
    print(f"  SHA-256: {sha256_file(path)}")
    if isinstance(obj, dict):
        if interesting_only:
            for k, v in obj.items():
                lk = k.lower()
                if any(token in lk for token in (
                    "status", "fold", "threshold", "target", "version", "seed",
                    "source", "hash", "row", "partition", "model", "feature",
                    "problem", "outer_test", "calibration", "development",
                    "router", "metric", "selection", "candidate",
                )):
                    rendered = repr(v)
                    if len(rendered) > 500:
                        rendered = rendered[:497] + "..."
                    print(f"  {k}: {rendered}")
        else:
            print(json.dumps(obj, ensure_ascii=False, indent=2)[:10000])
    else:
        print(f"  JSON top-level type: {type(obj).__name__}")
    return obj


def inspect_parquet(path: Path, label: str):
    print(f"\n--- {label}: {path} ---")
    if not path.exists():
        check(False, f"{label} exists")
        return
    check(True, f"{label} exists")
    try:
        pf = pq.ParquetFile(path)
        names = pf.schema.names
        print(f"  rows (metadata): {pf.metadata.num_rows}")
        print(f"  columns ({len(names)}): {names}")
    except Exception as exc:
        check(False, f"{label} parquet metadata readable ({exc})")
        return
    check(True, f"{label} parquet metadata readable")

    # Read only identity/split metadata columns. Never load gold-label/value columns.
    tokens = ("query_id", "query_key", "sentence_id", "outer", "fold", "split", "partition")
    selected = [n for n in names if any(t in n.lower() for t in tokens)]
    if not selected:
        print("  No obvious identity/split columns selected for values.")
        return
    try:
        table = pq.read_table(path, columns=selected)
        frame = table.to_pandas()
        print(f"  identity/split columns read ({len(selected)}): {selected}")
        for col in selected:
            series = frame[col]
            nunique = int(series.nunique(dropna=True))
            print(f"  {col}: non-null={int(series.notna().sum())}, unique={nunique}")
            low = col.lower()
            if any(t in low for t in ("fold", "split", "partition")) and nunique <= 30:
                counts = series.astype("string").fillna("<null>").value_counts(dropna=False)
                print(f"    counts: {counts.to_dict()}")
        identity_cols = [n for n in selected if n.lower() in {"query_id", "query_key", "sentence_id"}]
        if len(identity_cols) >= 2:
            duplicates = int(frame.duplicated(identity_cols).sum())
            print(f"  duplicates on {identity_cols}: {duplicates}")
    except Exception as exc:
        check(False, f"{label} identity/split columns can be read ({exc})")


print("=" * 94)
print("FAJC HELD-OUT SOURCE / FROZEN POLICY AUDIT")
print("Read-only. Reads parquet schema and only identity/split columns; does not load label columns.")
print("No model calls and no files written.")
print("=" * 94)
print("Working directory:", ROOT)

# Frozen development and split/source artifact metadata.
inspect_parquet(CANONICAL, "Canonical benchmark source")
inspect_parquet(QUERY_INDEX, "Query index")
inspect_parquet(ASSIGNMENTS, "Nested split assignments")
inspect_parquet(DEV, "Frozen development/calibration artifact")

split_manifest = print_json_metadata(SPLIT_MANIFEST, "Nested split manifest", interesting_only=False)
if isinstance(split_manifest, dict):
    print("\n--- SPLIT MANIFEST KEY SUMMARY ---")
    print("  top-level keys:", sorted(split_manifest.keys()))

# Check development hash and NLI feature provenance metadata.
print("\n--- Frozen development hash check ---")
if DEV.exists():
    dev_hash = sha256_file(DEV)
    check(dev_hash == EXPECTED_DEV_SHA, f"development artifact SHA-256 = {dev_hash}")
else:
    check(False, "development artifact exists for hash verification")

feature_manifest = print_json_metadata(NLI_FEATURE_MANIFEST, "NLI feature manifest", interesting_only=True)
cal_audit = print_json_metadata(CAL_AUDIT, "Independent calibration policy audit", interesting_only=True)
if isinstance(cal_audit, dict):
    problems = cal_audit.get("problems", [])
    check(cal_audit.get("status") == "PASS", "Calibration audit status is PASS")
    check(not problems, f"Calibration audit has no problems (count={len(problems) if isinstance(problems, list) else 'unknown'})")
    if "outer_test_used_by_audit" in cal_audit:
        check(cal_audit.get("outer_test_used_by_audit") is False, "Calibration audit did not use outer-test rows")

# Verify every fold policy and model file exists and fingerprint it without loading joblib.
print("\n--- Frozen per-fold policy packages ---")
for fold in range(5):
    fold_dir = POLICY_ROOT / f"outer_fold_{fold}"
    policy_path = fold_dir / "frozen_routing_policy.json"
    router_path = fold_dir / "nli_router.joblib"
    print(f"\nFold {fold}: {fold_dir}")
    check(fold_dir.is_dir(), f"fold {fold} directory exists")
    check(policy_path.is_file(), f"fold {fold} frozen_routing_policy.json exists")
    check(router_path.is_file(), f"fold {fold} nli_router.joblib exists")
    if policy_path.is_file():
        try:
            policy = load_json(policy_path)
            print("  policy sha256:", sha256_file(policy_path))
            print("  policy keys:", sorted(policy.keys()) if isinstance(policy, dict) else type(policy).__name__)
            if isinstance(policy, dict):
                for k, v in policy.items():
                    if any(t in k.lower() for t in ("fold", "threshold", "target", "version", "seed", "hash", "source", "router", "model", "calibration", "selection", "route")):
                        print(f"  {k}: {repr(v)[:500]}")
                if "outer_fold" in policy:
                    check(str(policy.get("outer_fold")) == str(fold), f"fold {fold} policy fold ID matches directory")
                elif "outer_evaluation_fold" in policy:
                    check(str(policy.get("outer_evaluation_fold")) == str(fold), f"fold {fold} policy fold ID matches directory")
        except Exception as exc:
            check(False, f"fold {fold} policy parses ({exc})")
    if router_path.is_file():
        print("  router joblib sha256:", sha256_file(router_path))

# Audit baseline fold files' record counts and identity coverage without touching labels.
print("\n--- Canonical vanilla baseline fold identity inventory ---")
expected_rows = {0: 274, 1: 277, 2: 271, 3: 261, 4: 269}
for judge_dir in (BASELINE_ROOT / "local_qwen3_8b", BASELINE_ROOT / "gemini_3_5_flash_lite", BASELINE_ROOT / "groq_gpt_oss_120b"):
    if not judge_dir.is_dir():
        print(f"  Missing judge directory: {judge_dir}")
        continue
    judge = judge_dir.name
    print(f"\n{judge}")
    for fold, expected_n in expected_rows.items():
        path = judge_dir / f"outer_fold_{fold}.jsonl"
        if not path.is_file():
            print(f"  [FAIL] missing fold {fold}: {path}")
            issues.append(f"missing baseline {judge} fold {fold}")
            continue
        total = 0
        judgment_keys = []
        bad_json = 0
        other_types = Counter()
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    bad_json += 1
                    continue
                total += 1
                record_type = r.get("record_type", "<missing>")
                other_types[record_type] += 1
                if record_type == "baseline_judgment" and r.get("verdict") in {"Supported", "Not Supported"}:
                    judgment_keys.append(make_key(r.get("outer_fold", fold), r.get("query_id"), r.get("sentence_id")))
        unique_n = len(set(judgment_keys))
        okay = total >= expected_n and unique_n == expected_n and bad_json == 0
        check(okay, f"{judge} fold {fold}: {unique_n} unique canonical verdict keys (expected {expected_n}), malformed lines={bad_json}")
        print(f"  fold {fold}: total_records={total}, record_types={dict(other_types)}, unique_verdict_keys={unique_n}")

print("\n" + "=" * 94)
if issues:
    print(f"PREFLIGHT NEEDS REVIEW: {len(issues)} issue(s) logged.")
    for issue in issues[:30]:
        print(" -", issue)
    print("This audit is an inventory/check, not permission to invoke held-out verifiers.")
else:
    print("INVENTORY CHECKS PASS. This is not yet authorization to run held-out verifiers.")
print("No files were written.")
