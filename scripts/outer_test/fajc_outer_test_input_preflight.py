#!/usr/bin/env python3
"""Read-only FAJC outer-test text/split/policy preflight.

Reads only text and identity columns from the canonical parquet; never loads gold
label columns. Makes no model/API calls and writes no files.
Run from the repository root with: python .\fajc_outer_test_input_preflight.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path.cwd()
CANONICAL = ROOT / "data/processed/memerag_ext_canonical.parquet"
QUERY_INDEX = ROOT / "data/processed/memerag_ext_query_index.parquet"
SPLITS = ROOT / "splits/memerag_ext_nested_assignments.parquet"
SPLIT_MANIFEST = ROOT / "splits/memerag_ext_nested_manifest.json"
DEV_CAL = ROOT / "experiments/runs/fajc_rag/development/fajc_development_calibration.parquet"
NLI_FEATURE_MANIFEST = ROOT / "experiments/runs/fajc_rag/router_v1_2_nli/nli_feature_manifest.json"
CAL_AUDIT = ROOT / "experiments/runs/fajc_rag/router_v1_2_nli_calibration_policy/nli_router_calibration_independent_audit.json"
POLICY_ROOT = ROOT / "experiments/runs/fajc_rag/router_v1_2_nli_calibration_policy"
PROPOSED_OUTPUT = ROOT / "experiments/runs/fajc_rag/outer_test_nli_features_v1_2"

EXPECTED_DEV_CAL_SHA = "a9269f7d7071dd3ee3b3d7e919d29d7ff8df6e18f8db435629ce8c64f9714511"
EXPECTED_DEV_FEATURE_SHA = "55daa2b39a29a9884510258a51f90a58131e0a6927d339e822049b6c5b2d5b92"
EXPECTED_ASSIGNMENTS_SHA = "a5691dcb56fc793bd6356c27ce766fdbc930456176771f20713e53ae45f39164"
EXPECTED_QUERY_INDEX_SHA = "b78b53349ad05096e9769fdc8521ce92459c78a481251d863f2184508f56a9f2"
EXPECTED_FOLD_ROWS = {0: 274, 1: 277, 2: 271, 3: 261, 4: 269}
EXPECTED_THRESHOLDS = {0: 0.52, 1: 0.34, 2: 0.40, 3: 0.38, 4: 0.36}

# These are the only canonical-parquet columns loaded. Gold-label columns are intentionally excluded.
CANONICAL_TEXT_COLUMNS = ["language", "query_id", "sentence_id", "query", "context_json", "sentence"]
QUERY_INDEX_COLUMNS = ["language", "query_id", "query_key", "context_group_id", "n_sentence_rows"]
SPLIT_COLUMNS = ["language", "query_id", "query_key", "outer_fold"]
DEV_CAL_COLUMNS = ["language", "query_id", "sentence_id", "outer_evaluation_fold", "fajc_partition"]
EXPECTED_FEATURE_COLUMNS = [
    f"nli_{cls}_{stat}"
    for cls in ("entailment", "neutral", "contradiction")
    for stat in ("max", "mean", "top2_mean", "min", "std")
]

problems: list[str] = []
passed = 0

def check(ok: bool, message: str) -> None:
    global passed
    print(f"  [{'PASS' if ok else 'FAIL'}] {message}")
    if ok:
        passed += 1
    else:
        problems.append(message)

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def norm_text(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip()

def normalize_identity(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["language"] = norm_text(out["language"]).str.upper()
    out["query_id"] = norm_text(out["query_id"])
    out["sentence_id"] = pd.to_numeric(out["sentence_id"], errors="raise").astype(int)
    return out

def identity_set(frame: pd.DataFrame) -> set[tuple[str, str, int]]:
    return set(zip(frame["language"], frame["query_id"], frame["sentence_id"].astype(int)))

def parse_context(value: Any) -> list[str]:
    obj = json.loads(value) if isinstance(value, str) else value
    if not isinstance(obj, list) or len(obj) != 5:
        raise ValueError("context_json must be a list containing exactly five passages")
    texts: list[str] = []
    for i, item in enumerate(obj):
        if not isinstance(item, dict) or not isinstance(item.get("text"), str):
            raise ValueError(f"invalid passage schema at index {i}")
        text = item["text"].strip()
        if not text:
            raise ValueError(f"empty passage at index {i}")
        texts.append(text)
    return texts

print("=" * 94)
print("FAJC OUTER-TEST INPUT PREFLIGHT")
print("Read-only; gold-label columns not loaded; no model calls; no files written")
print(f"Working directory: {ROOT}")
print("=" * 94)

required_paths = [CANONICAL, QUERY_INDEX, SPLITS, SPLIT_MANIFEST, DEV_CAL, NLI_FEATURE_MANIFEST, CAL_AUDIT]
for path in required_paths:
    check(path.is_file(), f"Required source/artifact exists: {path.relative_to(ROOT)}")
if problems:
    print(f"\nPREFLIGHT BLOCKED: {len(problems)} missing required path(s).")
    raise SystemExit(1)

# Validate split-manifest provenance before joining.
manifest = json.loads(SPLIT_MANIFEST.read_text(encoding="utf-8"))
check(manifest.get("status") == "PASS", "Nested split manifest status is PASS")
check(manifest.get("dataset") == "MEMERAG-EXT", "Split manifest dataset is MEMERAG-EXT")
check(manifest.get("seed") == 42 and manifest.get("n_folds") == 5, "Split manifest seed/fold count are 42/5")
check(manifest.get("expected_queries") == 750 and manifest.get("expected_sentence_rows") == 1352,
      "Split manifest expected benchmark size is 750 queries / 1352 sentence rows")
assignments_hash = sha256_file(SPLITS)
query_index_hash = sha256_file(QUERY_INDEX)
check(assignments_hash == EXPECTED_ASSIGNMENTS_SHA, f"Split-assignment file hash matches expected ({assignments_hash})")
check(query_index_hash == EXPECTED_QUERY_INDEX_SHA, f"Query-index file hash matches expected ({query_index_hash})")
check(manifest.get("assignments", {}).get("sha256") == assignments_hash,
      "Split manifest assignment hash matches the assignments parquet")
check(manifest.get("query_index", {}).get("sha256") == query_index_hash,
      "Split manifest query-index hash matches the query-index parquet")

# Text-only data load: explicitly request columns and verify labels are absent in memory.
canonical = pd.read_parquet(CANONICAL, columns=CANONICAL_TEXT_COLUMNS)
check(list(canonical.columns) == CANONICAL_TEXT_COLUMNS,
      "Canonical parquet loaded with text/identity columns only")
label_names = {"gold_factuality", "gold_relevance", "gold_fine_grained_factuality",
               "raw_factuality_json", "raw_relevance_json", "raw_fine_grained_factuality_json"}
check(not (label_names & set(canonical.columns)), "No gold-label or label-derived columns loaded")
canonical = normalize_identity(canonical)
canonical["query"] = norm_text(canonical["query"])
canonical["sentence"] = norm_text(canonical["sentence"])
check(len(canonical) == 1352, f"Canonical text rows = 1352 (found {len(canonical)})")
check(canonical["query_id"].nunique() == 750, f"Canonical unique queries = 750 (found {canonical['query_id'].nunique()})")
check(not canonical.duplicated(["language", "query_id", "sentence_id"]).any(),
      "Canonical language/query/sentence identity keys are unique")
check(canonical["query"].str.len().gt(0).all() and canonical["sentence"].str.len().gt(0).all(),
      "All questions and candidate sentences are non-empty")

# Verify query index and outer-fold assignment keys before joining text.
qidx = pd.read_parquet(QUERY_INDEX, columns=QUERY_INDEX_COLUMNS)
qidx["language"] = norm_text(qidx["language"]).str.upper()
qidx["query_id"] = norm_text(qidx["query_id"])
qidx["query_key"] = norm_text(qidx["query_key"])
qidx["context_group_id"] = pd.to_numeric(qidx["context_group_id"], errors="raise").astype(int)
check(len(qidx) == 750 and not qidx.duplicated(["language", "query_id"]).any(),
      "Query index has 750 unique language/query identities")

splits = pd.read_parquet(SPLITS, columns=SPLIT_COLUMNS)
splits["language"] = norm_text(splits["language"]).str.upper()
splits["query_id"] = norm_text(splits["query_id"])
splits["query_key"] = norm_text(splits["query_key"])
splits["outer_fold"] = pd.to_numeric(splits["outer_fold"], errors="raise").astype(int)
check(len(splits) == 750 and not splits.duplicated(["language", "query_id"]).any(),
      "Split assignments have 750 unique language/query identities")
check(set(splits["outer_fold"].unique()) == set(range(5)), "Outer fold IDs are exactly 0–4")

query_map = qidx.merge(
    splits,
    on=["language", "query_id"],
    how="outer",
    suffixes=("_index", "_split"),
    validate="one_to_one",
    indicator=True,
)
check(query_map["_merge"].eq("both").all(), "Query index and split assignments have exact identity coverage")
check(query_map["query_key_index"].eq(query_map["query_key_split"]).all(),
      "Query keys agree between query index and split assignments")
query_map = query_map[["language", "query_id", "query_key_index", "context_group_id", "outer_fold"]].rename(
    columns={"query_key_index": "query_key"}
)

joined = canonical.merge(
    query_map,
    on=["language", "query_id"],
    how="left",
    validate="many_to_one",
    indicator=True,
)
check(joined["_merge"].eq("both").all(), "Every canonical text row maps to exactly one outer fold")
joined = joined.drop(columns=["_merge"])
check(joined["outer_fold"].notna().all(), "All sentence rows have an outer-fold assignment")
joined["outer_fold"] = joined["outer_fold"].astype(int)

# Validate context schema and all fold-specific held-out row partitions.
context_errors = []
for row in joined.itertuples(index=False):
    try:
        parse_context(row.context_json)
    except Exception as exc:
        context_errors.append((row.language, row.query_id, row.sentence_id, str(exc)))
        if len(context_errors) >= 5:
            break
check(not context_errors, "Every canonical row has exactly five non-empty context passages")
if context_errors:
    print("  Context examples:", context_errors)

all_keys = identity_set(joined)
fold_keys: dict[int, set[tuple[str, str, int]]] = {}
for fold, expected_rows in EXPECTED_FOLD_ROWS.items():
    subset = joined[joined["outer_fold"] == fold]
    keys = identity_set(subset)
    fold_keys[fold] = keys
    check(len(subset) == expected_rows and len(keys) == expected_rows,
          f"Outer fold {fold}: exactly {expected_rows} held-out sentence rows")
    check(subset["query_id"].nunique() == 150,
          f"Outer fold {fold}: exactly 150 held-out queries")
    print(f"  Fold {fold}: rows={len(subset)}, queries={subset['query_id'].nunique()}, threshold={EXPECTED_THRESHOLDS[fold]:.2f}")

combined_test_keys: set[tuple[str, str, int]] = set()
for fold, keys in fold_keys.items():
    check(not (combined_test_keys & keys), f"Outer fold {fold} test identities do not overlap earlier folds")
    combined_test_keys |= keys
check(combined_test_keys == all_keys, "The five outer-test folds partition all 1352 canonical sentence identities exactly once")

# For each outer fold, confirm that the frozen DEV/CAL identity set is exactly the complement of that fold's test rows.
check(sha256_file(DEV_CAL) == EXPECTED_DEV_CAL_SHA,
      "Frozen DEV/CAL source hash matches the already-audited artifact")
devcal = pd.read_parquet(DEV_CAL, columns=DEV_CAL_COLUMNS)
devcal = normalize_identity(devcal)
devcal["outer_evaluation_fold"] = pd.to_numeric(devcal["outer_evaluation_fold"], errors="raise").astype(int)
devcal["fajc_partition"] = norm_text(devcal["fajc_partition"]).str.lower()
check(set(devcal["fajc_partition"].unique()).issubset({"development", "calibration"}),
      "DEV/CAL source contains only development/calibration partition labels")
for fold, test_keys in fold_keys.items():
    dcf = devcal[devcal["outer_evaluation_fold"] == fold]
    dcf_keys = identity_set(dcf)
    expected_complement = all_keys - test_keys
    check(not dcf.duplicated(["language", "query_id", "sentence_id"]).any(),
          f"Fold {fold} DEV/CAL identity rows are unique within that fold")
    check(dcf_keys == expected_complement,
          f"Fold {fold} DEV/CAL identities equal the complement of outer-test identities")
    print(f"  Fold {fold}: DEV/CAL unique identities={len(dcf_keys)}, expected complement={len(expected_complement)}")

# Verify feature and policy artifacts are the approved frozen version.
feature_manifest = json.loads(NLI_FEATURE_MANIFEST.read_text(encoding="utf-8"))
check(feature_manifest.get("status") == "FEATURES_AUDITED_PASS" and feature_manifest.get("independent_audit_status") == "PASS",
      "Development NLI features have independent audit PASS")
check(feature_manifest.get("feature_file_sha256") == EXPECTED_DEV_FEATURE_SHA,
      "Frozen development NLI feature hash matches expected")
check(feature_manifest.get("model_id") == "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
      "Pinned NLI model ID is correct")
check(feature_manifest.get("model_revision") == "8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c",
      "Pinned NLI model revision is correct")
check(feature_manifest.get("feature_columns") == EXPECTED_FEATURE_COLUMNS,
      "Development feature definitions match the expected 15 NLI features")

cal_audit = json.loads(CAL_AUDIT.read_text(encoding="utf-8"))
check(cal_audit.get("status") == "PASS" and cal_audit.get("problems") == [],
      "Independent frozen calibration-policy audit passed with no problems")
check(cal_audit.get("source_artifact_sha256") == EXPECTED_DEV_CAL_SHA,
      "Calibration policy was audited against the frozen DEV/CAL source")
check(cal_audit.get("feature_table_sha256") == EXPECTED_DEV_FEATURE_SHA,
      "Calibration policy audit refers to the frozen NLI feature table")
check(cal_audit.get("outer_test_used_by_audit") is False,
      "Calibration audit confirms outer-test rows were not used")

policy_ok = True
for fold, expected_threshold in EXPECTED_THRESHOLDS.items():
    fold_dir = POLICY_ROOT / f"outer_fold_{fold}"
    policy_path = fold_dir / "frozen_routing_policy.json"
    model_path = fold_dir / "nli_router.joblib"
    if not policy_path.is_file() or not model_path.is_file():
        check(False, f"Fold {fold} policy and router package exist")
        policy_ok = False
        continue
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    valid = (
        policy.get("outer_fold") == fold
        and policy.get("threshold") == expected_threshold
        and policy.get("outer_test_used") is False
        and policy.get("features_sha256") == EXPECTED_DEV_FEATURE_SHA
        and policy.get("feature_columns") == EXPECTED_FEATURE_COLUMNS
    )
    check(valid, f"Fold {fold} frozen router/policy metadata matches fold, threshold and feature hash")
    if not valid:
        policy_ok = False

check(not PROPOSED_OUTPUT.exists(),
      f"Proposed new output directory does not already exist: {PROPOSED_OUTPUT.relative_to(ROOT)}")

print("\n" + "=" * 94)
if problems:
    print(f"PREFLIGHT BLOCKED: {len(problems)} check(s) failed.")
    for item in problems:
        print(" -", item)
    raise SystemExit(1)
print(f"PREFLIGHT PASS: {passed} checks passed.")
print("No labels were loaded; no model calls were made; no files were written.")
print("This authorizes only the next engineering step (outer-test NLI feature extraction), not verifier calls or performance analysis.")
