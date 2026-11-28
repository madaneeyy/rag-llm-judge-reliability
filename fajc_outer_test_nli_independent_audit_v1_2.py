#!/usr/bin/env python3
"""Independent audit for FAJC-RAG outer-test NLI feature artifacts.

Run from the project root:
    python .\\fajc_outer_test_nli_independent_audit_v1_2.py

Reads text, identity, split, and feature artifacts only. It does NOT load gold-label
columns, run NLI inference, call any verifier, or compute performance metrics.
It independently recomputes the feature summaries and verifies tokenizer/window
alignment using the already-cached pinned tokenizer (local_files_only=True).

On completion it writes an audit JSON + Markdown report inside the outer-test
feature directory. If every check passes, it updates only the run manifest's audit
status/report pointers; feature, passage, and window parquet files remain unchanged.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path.cwd()
CANONICAL = Path("data/processed/memerag_ext_canonical.parquet")
QUERY_INDEX = Path("data/processed/memerag_ext_query_index.parquet")
ASSIGNMENTS = Path("splits/memerag_ext_nested_assignments.parquet")
SPLIT_MANIFEST = Path("splits/memerag_ext_nested_manifest.json")
DEV_CAL = Path("experiments/runs/fajc_rag/development/fajc_development_calibration.parquet")
POLICY_ROOT = Path("experiments/runs/fajc_rag/router_v1_2_nli_calibration_policy")
OUTPUT_DIR = Path("experiments/runs/fajc_rag/outer_test_nli_features_v1_2")
EXPECTED_ASSIGNMENTS_SHA256 = "a5691dcb56fc793bd6356c27ce766fdbc930456176771f20713e53ae45f39164"
EXPECTED_QUERY_INDEX_SHA256 = "b78b53349ad05096e9769fdc8521ce92459c78a481251d863f2184508f56a9f2"
EXPECTED_DEV_CAL_SHA256 = "a9269f7d7071dd3ee3b3d7e919d29d7ff8df6e18f8db435629ce8c64f9714511"
EXPECTED_DEV_FEATURE_SHA256 = "55daa2b39a29a9884510258a51f90a58131e0a6927d339e822049b6c5b2d5b92"
MODEL_ID = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
MODEL_REVISION = "8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c"
FOLD_ROWS = {0: 274, 1: 277, 2: 271, 3: 261, 4: 269}
THRESHOLDS = {0: 0.52, 1: 0.34, 2: 0.40, 3: 0.38, 4: 0.36}
CANONICAL_COLS = ["language", "query_id", "sentence_id", "query", "context_json", "sentence"]
QUERY_COLS = ["language", "query_id", "query_key", "context_group_id"]
ASSIGNMENT_COLS = ["language", "query_id", "query_key", "context_group_id", "outer_fold"]
NLI_CLASSES = ["entailment", "neutral", "contradiction"]
STAT_NAMES = ["max", "mean", "top2_mean", "min", "std"]
FEATURE_COLUMNS = [f"nli_{cls}_{stat}" for cls in NLI_CLASSES for stat in STAT_NAMES]
EXPECTED_STATUS = "OUTER_TEST_FEATURES_EXTRACTED_PENDING_INDEPENDENT_AUDIT"
AUDIT_JSON_NAME = "nli_outer_test_independent_audit.json"
AUDIT_MD_NAME = "nli_outer_test_independent_audit.md"

issues: list[str] = []
checks_passed = 0
checks_failed = 0


def check(condition: bool, description: str) -> None:
    global checks_passed, checks_failed
    if condition:
        checks_passed += 1
        print(f"  [PASS] {description}")
    else:
        checks_failed += 1
        issues.append(description)
        print(f"  [FAIL] {description}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def norm(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    s = str(value).strip()
    if s.endswith(".0") and s[:-2].lstrip("-").isdigit():
        s = s[:-2]
    return s


def identity_key(language: Any, query_id: Any, sentence_id: Any) -> tuple[str, str, str]:
    return (norm(language).upper(), norm(query_id), norm(sentence_id))


def identity_record_id(language: Any, query_id: Any, sentence_id: Any) -> str:
    identity = [norm(language).upper(), norm(query_id), int(norm(sentence_id))]
    return hashlib.sha256(json.dumps(identity, ensure_ascii=False).encode("utf-8")).hexdigest()


def parse_context(value: Any, label: str) -> list[str]:
    obj = json.loads(value) if isinstance(value, str) else value
    if not isinstance(obj, list) or len(obj) != 5:
        raise ValueError(f"{label}: expected exactly five context passages")
    out: list[str] = []
    for i, item in enumerate(obj):
        if not isinstance(item, dict) or not isinstance(item.get("text"), str):
            raise ValueError(f"{label}: invalid passage object at index {i}")
        text = item["text"].strip()
        if not text:
            raise ValueError(f"{label}: empty passage at index {i}")
        out.append(text)
    return out


def no_label_like_columns(frame: pd.DataFrame) -> bool:
    return not any(col.lower().startswith("gold_") or "label" in col.lower() for col in frame.columns)


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def main() -> int:
    print("=" * 96)
    print("FAJC OUTER-TEST NLI FEATURES — INDEPENDENT AUDIT v1.2")
    print("No gold labels loaded; no NLI inference; no verifier calls; no performance metrics")
    print(f"Working directory: {ROOT.resolve()}")
    print("=" * 96)

    required_paths = [CANONICAL, QUERY_INDEX, ASSIGNMENTS, SPLIT_MANIFEST, DEV_CAL, OUTPUT_DIR]
    missing = [str(p) for p in required_paths if not p.is_file() and p != OUTPUT_DIR]
    check(not missing, "All source, split, DEV/CAL, and output directory paths exist")
    if missing or not OUTPUT_DIR.is_dir():
        for p in missing:
            print(f"  Missing: {p}")
        if not OUTPUT_DIR.is_dir():
            print(f"  Missing output directory: {OUTPUT_DIR}")
        return 2

    manifest_path = OUTPUT_DIR / "nli_feature_manifest.json"
    check(manifest_path.is_file(), "Outer-test NLI feature manifest exists")
    if not manifest_path.is_file():
        return 2
    manifest_sha_before = sha256_file(manifest_path)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        split_manifest = json.loads(SPLIT_MANIFEST.read_text(encoding="utf-8"))
        policy_audit = json.loads((POLICY_ROOT / "nli_router_calibration_independent_audit.json").read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"Unable to parse one of the required JSON manifests: {exc}")
        return 2

    print("\n--- 1. Manifest, hashes, model and policy provenance ---")
    check(manifest.get("experiment_id") == "EXP3_FAJC_NLI_ROUTER_V1_2_OUTER_TEST", "Correct outer-test experiment ID")
    check(manifest.get("run_mode") == "outer_test", "Run mode is outer_test")
    check(manifest.get("status") in {EXPECTED_STATUS, "OUTER_TEST_FEATURES_AUDITED_PASS"}, "Run manifest has an expected pre-audit or audited status")
    check(manifest.get("model_id") == MODEL_ID, "Pinned NLI model ID matches")
    check(manifest.get("model_revision") == MODEL_REVISION, "Pinned NLI model revision matches")
    check(manifest.get("model_num_labels") == 3, "NLI model reports three semantic labels")
    check(manifest.get("model_id2label") == {"0": "entailment", "1": "neutral", "2": "contradiction"}, "NLI model label map matches frozen mapping")
    check(manifest.get("semantic_label_to_model_index") == {"entailment": 0, "neutral": 1, "contradiction": 2}, "Semantic NLI label indexes match the frozen mapping")
    check(manifest.get("max_sequence_length") == 512, "Model pair sequence limit is 512 tokens")
    check(manifest.get("passage_window_tokens") == 320 and manifest.get("passage_window_overlap_tokens") == 64, "Window size and overlap are 320/64 tokens")
    check(manifest.get("passages_per_record") == 5, "Exactly five context passages are expected per sentence")
    check(manifest.get("source_columns_loaded") == CANONICAL_COLS, "Only approved canonical text/identity columns were loaded")
    check(manifest.get("gold_label_columns_loaded") is False, "Manifest confirms no gold-label columns were loaded")
    check(manifest.get("gold_labels_used_for_feature_extraction") is False, "Manifest confirms labels were not used for feature extraction")
    check(manifest.get("outer_test_labels_or_predictions_used") is False, "Manifest confirms no outer-test labels or predictions were used")
    check(manifest.get("features_include_gold_labels") is False, "Manifest confirms features exclude gold labels")
    check(manifest.get("calibration_used_for_feature_selection") is False, "Calibration was not used for feature selection")
    check(manifest.get("frozen_nli_model_trained_or_finetuned") is False, "NLI model remained frozen")
    check(split_manifest.get("status") == "PASS" and split_manifest.get("dataset") == "MEMERAG-EXT", "Nested split manifest is the audited MEMERAG-EXT split")
    check(split_manifest.get("seed") == 42 and split_manifest.get("n_folds") == 5, "Nested split manifest has seed 42 and five folds")
    check(policy_audit.get("status") == "PASS" and policy_audit.get("problems") == [], "Frozen calibration-policy audit passed with no problems")
    check(policy_audit.get("outer_test_used_by_audit") is False, "Calibration-policy audit did not use outer-test data")
    check(policy_audit.get("source_artifact_sha256") == EXPECTED_DEV_CAL_SHA256, "Policy audit refers to the frozen DEV/CAL source")
    check(policy_audit.get("feature_table_sha256") == EXPECTED_DEV_FEATURE_SHA256, "Policy audit refers to the frozen development NLI feature table")

    expected_source_hashes = {
        "canonical_parquet_sha256": CANONICAL,
        "query_index_sha256": QUERY_INDEX,
        "assignments_sha256": ASSIGNMENTS,
        "split_manifest_sha256": SPLIT_MANIFEST,
        "dev_cal_source_sha256": DEV_CAL,
    }
    for manifest_key, path in expected_source_hashes.items():
        try:
            actual = sha256_file(path)
            check(manifest.get(manifest_key) == actual, f"Manifest source hash matches {path}")
        except OSError as exc:
            check(False, f"Could not hash {path}: {exc}")

    check(sha256_file(ASSIGNMENTS) == EXPECTED_ASSIGNMENTS_SHA256, "Frozen split assignments hash matches expected value")
    check(sha256_file(QUERY_INDEX) == EXPECTED_QUERY_INDEX_SHA256, "Frozen query-index hash matches expected value")
    check(sha256_file(DEV_CAL) == EXPECTED_DEV_CAL_SHA256, "Frozen DEV/CAL parquet hash matches expected value")
    artifact_paths = {
        "Feature parquet": (OUTPUT_DIR / str(manifest.get("feature_file", "nli_features.parquet")), manifest.get("feature_file_sha256")),
        "Passage-score parquet": (OUTPUT_DIR / str(manifest.get("passage_file", "nli_passage_scores.parquet")), manifest.get("passage_file_sha256")),
        "Window-audit parquet": (OUTPUT_DIR / str(manifest.get("window_file", "nli_window_audit.parquet")), manifest.get("window_file_sha256")),
    }
    for description, (artifact_path, recorded_hash) in artifact_paths.items():
        if not artifact_path.is_file():
            check(False, f"{description} exists")
            continue
        try:
            actual_hash = sha256_file(artifact_path)
            check(actual_hash == recorded_hash, f"{description} hash matches the run manifest")
        except OSError as exc:
            check(False, f"{description} can be hashed: {exc}")

    expected_fold_fingerprints: dict[str, dict[str, Any]] = {}
    for fold, threshold in THRESHOLDS.items():
        folder = POLICY_ROOT / f"outer_fold_{fold}"
        policy_path = folder / "frozen_routing_policy.json"
        router_path = folder / "nli_router.joblib"
        if not policy_path.is_file() or not router_path.is_file():
            check(False, f"Fold {fold} policy/router files exist")
            continue
        policy = json.loads(policy_path.read_text(encoding="utf-8"))
        fingerprints = {
            "threshold": threshold,
            "policy_sha256": sha256_file(policy_path),
            "router_sha256": sha256_file(router_path),
        }
        expected_fold_fingerprints[str(fold)] = fingerprints
        actual_fps = manifest.get("fold_policy_fingerprints", {}).get(str(fold), {})
        check(policy.get("outer_fold") == fold, f"Fold {fold} policy identifies the correct outer fold")
        check(abs(float(policy.get("threshold", -999)) - threshold) < 1e-12, f"Fold {fold} policy threshold remains frozen at {threshold:.2f}")
        check(policy.get("features_sha256") == EXPECTED_DEV_FEATURE_SHA256, f"Fold {fold} router uses the audited frozen DEV/CAL feature table")
        check(policy.get("outer_test_used") is False, f"Fold {fold} policy was frozen without outer-test use")
        check(actual_fps == fingerprints, f"Fold {fold} policy/router fingerprints in the extraction manifest match current files")

    print("\n--- 2. Load only text/identity and split metadata ---")
    # These column selections intentionally omit all gold or label-derived columns.
    canonical = pd.read_parquet(CANONICAL, columns=CANONICAL_COLS)
    query_index = pd.read_parquet(QUERY_INDEX, columns=QUERY_COLS)
    assignments = pd.read_parquet(ASSIGNMENTS, columns=ASSIGNMENT_COLS)
    devcal = pd.read_parquet(DEV_CAL, columns=["language", "query_id", "sentence_id", "outer_evaluation_fold", "fajc_partition"])
    check(list(canonical.columns) == CANONICAL_COLS, "Canonical parquet was loaded using text/identity columns only")
    check(no_label_like_columns(canonical), "No label-like columns are present in the loaded canonical frame")
    check(no_label_like_columns(devcal), "DEV/CAL audit frame includes only identity/fold/partition metadata")
    check(len(canonical) == 1352, "Canonical source has 1,352 sentence rows")
    check(len(query_index) == 750 and len(assignments) == 750, "Query index and split assignments each have 750 query rows")
    canonical_keys = [identity_key(r.language, r.query_id, r.sentence_id) for r in canonical.itertuples(index=False)]
    check(len(canonical_keys) == len(set(canonical_keys)), "Canonical language/query/sentence identities are unique")
    check(not canonical[CANONICAL_COLS].isna().any().any(), "Canonical text and identity fields have no nulls")
    check(not canonical["query"].astype(str).str.strip().eq("").any(), "No empty question text")
    check(not canonical["sentence"].astype(str).str.strip().eq("").any(), "No empty candidate sentence text")

    qmap = query_index.rename(columns={"context_group_id": "query_context_group_id"})
    joined = canonical.merge(qmap, on=["language", "query_id"], how="left", validate="many_to_one", indicator=True)
    check(joined["_merge"].eq("both").all(), "All canonical rows join to the query index")
    joined = joined.drop(columns=["_merge"])
    amap = assignments.rename(columns={"context_group_id": "split_context_group_id"})
    joined = joined.merge(amap, on=["language", "query_id", "query_key"], how="left", validate="many_to_one", indicator=True)
    check(joined["_merge"].eq("both").all(), "All canonical rows join to the outer-fold assignments")
    joined = joined.drop(columns=["_merge"])
    check((joined["query_context_group_id"].astype(str) == joined["split_context_group_id"].astype(str)).all(), "Query-index and split-assignment context groups agree")
    joined["context_group_id"] = joined["query_context_group_id"]
    joined["outer_fold"] = joined["outer_fold"].astype(int)
    fold_counts = {int(k): int(v) for k, v in joined.groupby("outer_fold").size().to_dict().items()}
    check(fold_counts == FOLD_ROWS, "Source outer-test fold counts equal the frozen 274/277/271/261/269 split")
    check(manifest.get("records_by_outer_fold") == {str(k): v for k, v in FOLD_ROWS.items()}, "Manifest fold counts match the frozen split")
    check(manifest.get("records_processed") == 1352, "Manifest records_processed equals 1,352")
    check(manifest.get("nli_passage_rows") == 6760, "Manifest passage rows equal 6,760")
    check(manifest.get("nli_window_rows") == 7519, "Manifest NLI window rows equal 7,519")
    check(manifest.get("feature_columns") == FEATURE_COLUMNS, "Manifest uses the exact frozen set of 15 NLI feature columns")

    source_by_rid: dict[str, Any] = {}
    expected_rid_by_key: dict[tuple[str, str, str], str] = {}
    for row in joined.itertuples(index=False):
        rid = identity_record_id(row.language, row.query_id, row.sentence_id)
        source_by_rid[rid] = row
        expected_rid_by_key[identity_key(row.language, row.query_id, row.sentence_id)] = rid
        try:
            passages = parse_context(row.context_json, f"{row.language}/{row.query_id}/{row.sentence_id}")
        except Exception as exc:
            issues.append(f"Invalid context for {row.language}/{row.query_id}/{row.sentence_id}: {exc}")
    check(len(source_by_rid) == 1352, "All 1,352 source records have unique independent record IDs")
    check(not issues or all("Invalid context" not in issue for issue in issues), "Every source row has exactly five non-empty context passages")

    # Per-fold DEV/CAL identity complement audit. Do not load labels or router targets.
    devcal_ok = True
    for fold in range(5):
        test_keys = {
            identity_key(r.language, r.query_id, r.sentence_id)
            for r in joined.loc[joined["outer_fold"].eq(fold), ["language", "query_id", "sentence_id"]].itertuples(index=False)
        }
        fold_rows = devcal[devcal["outer_evaluation_fold"].astype(int).eq(fold)]
        devcal_keys = {
            identity_key(r.language, r.query_id, r.sentence_id)
            for r in fold_rows[["language", "query_id", "sentence_id"]].drop_duplicates().itertuples(index=False)
        }
        expected_comp = {
            identity_key(r.language, r.query_id, r.sentence_id)
            for r in joined.loc[joined["outer_fold"].ne(fold), ["language", "query_id", "sentence_id"]].itertuples(index=False)
        }
        ok = not (test_keys & devcal_keys) and devcal_keys == expected_comp and fold_rows["query_id"].nunique() == 600
        devcal_ok &= ok
        if not ok:
            issues.append(f"Fold {fold}: DEV/CAL identities do not equal the outer-test complement")
    check(devcal_ok, "For every fold, DEV/CAL identities are exactly the complement of that fold's held-out queries")

    print("\n--- 3. Load generated artifacts and check identities / label embargo ---")
    feature_path = OUTPUT_DIR / str(manifest.get("feature_file", "nli_features.parquet"))
    passage_path = OUTPUT_DIR / str(manifest.get("passage_file", "nli_passage_scores.parquet"))
    window_path = OUTPUT_DIR / str(manifest.get("window_file", "nli_window_audit.parquet"))
    features = pd.read_parquet(feature_path)
    passages = pd.read_parquet(passage_path)
    windows = pd.read_parquet(window_path)
    check(no_label_like_columns(features), "Feature table contains no gold/label-like columns")
    check(no_label_like_columns(passages), "Passage table contains no gold/label-like columns")
    check(no_label_like_columns(windows), "Window table contains no gold/label-like columns")
    check(len(features) == 1352 and len(passages) == 6760 and len(windows) == 7519, "Artifact row counts are 1,352 features / 6,760 passages / 7,519 windows")
    check("premise_text" not in windows.columns and "hypothesis_text" not in windows.columns, "Window table stores hashes/offsets, not full text copies")
    check(set(FEATURE_COLUMNS).issubset(features.columns), "Feature table contains all 15 declared feature columns")
    check(no_label_like_columns(features) and no_label_like_columns(passages) and no_label_like_columns(windows), "All generated tables exclude gold-label columns")

    for frame, name in ((features, "features"), (passages, "passages"), (windows, "windows")):
        check("nli_record_id" in frame.columns and frame["nli_record_id"].notna().all(), f"{name} rows have non-null record IDs")
        if "outer_fold" in frame.columns:
            check(frame["outer_fold"].notna().all(), f"{name} rows have non-null outer-fold IDs")
        else:
            check(False, f"{name} table contains an outer-fold field")

    feature_ids = set(features["nli_record_id"].astype(str))
    check(not features["nli_record_id"].astype(str).duplicated().any(), "Feature table has no duplicate record IDs")
    check(feature_ids == set(source_by_rid), "Feature record IDs exactly match all canonical outer-test sentence identities")
    expected_feature_counts = Counter(int(row.outer_fold) for row in joined.itertuples(index=False))
    actual_feature_counts = Counter(int(v) for v in features["outer_fold"].astype(int).tolist())
    check(dict(actual_feature_counts) == dict(expected_feature_counts), "Feature row fold counts match source split")

    expected_meta_bad = []
    for row in features.itertuples(index=False):
        rid = str(row.nli_record_id)
        source = source_by_rid.get(rid)
        if source is None:
            expected_meta_bad.append(f"feature record ID not in source: {rid}")
            continue
        expected = {
            "language": norm(source.language).upper(),
            "query_id": norm(source.query_id),
            "sentence_id": norm(source.sentence_id),
            "query_key": norm(source.query_key),
            "context_group_id": norm(source.context_group_id),
            "outer_fold": int(source.outer_fold),
        }
        actual = {
            "language": norm(row.language).upper(),
            "query_id": norm(row.query_id),
            "sentence_id": norm(row.sentence_id),
            "query_key": norm(row.query_key),
            "context_group_id": norm(row.context_group_id),
            "outer_fold": int(row.outer_fold),
        }
        if actual != expected:
            expected_meta_bad.append(f"metadata mismatch for {rid}: {actual} != {expected}")
        if rid != identity_record_id(row.language, row.query_id, row.sentence_id):
            expected_meta_bad.append(f"record ID hash mismatch for {rid}")
    check(not expected_meta_bad, "Feature identity metadata, record-ID hashes, query keys, context groups and folds match source")
    for problem in expected_meta_bad[:5]:
        print("    detail:", problem)

    # Check numeric feature values before aggregation checks.
    try:
        feature_values = features[FEATURE_COLUMNS].to_numpy(dtype=float)
        check(np.isfinite(feature_values).all(), "All aggregated NLI feature values are finite")
        check((feature_values >= -1e-7).all() and (feature_values <= 1.0 + 1e-7).all(), "All NLI feature values lie in [0,1]")
    except Exception as exc:
        check(False, f"Feature table numerical fields can be validated: {exc}")

    required_passage_cols = {
        "nli_record_id", "outer_fold", "language", "query_id", "sentence_id", "query_key",
        "context_group_id", "passage_index", "passage_token_count", "window_count",
        "passage_char_count", "candidate_token_count",
    } | {f"nli_passage_{cls}_{stat}_window" for cls in NLI_CLASSES for stat in ("max", "mean")}
    check(required_passage_cols.issubset(passages.columns), "Passage table contains required score and alignment columns")
    if required_passage_cols.issubset(passages.columns):
        check(set(passages["nli_record_id"].astype(str)) == feature_ids, "Passage record IDs exactly match feature records")
        passage_count_by_id = passages.groupby(passages["nli_record_id"].astype(str)).size()
        check(len(passages) == 5 * len(features) and (passage_count_by_id == 5).all(), "Every feature record has exactly five passage rows")
        pidx_ok = all(sorted(group["passage_index"].astype(int).tolist()) == [0, 1, 2, 3, 4] for _, group in passages.groupby(passages["nli_record_id"].astype(str)))
        check(pidx_ok, "Each record's passage indices are exactly 0 through 4")
    else:
        passage_count_by_id = pd.Series(dtype=int)

    required_window_cols = {
        "nli_record_id", "outer_fold", "language", "query_id", "sentence_id", "query_key",
        "context_group_id", "passage_index", "window_index", "passage_token_count",
        "window_start_token", "window_end_token", "window_token_count", "context_char_start",
        "context_char_end", "nli_pair_tokens", "max_seq_length", "premise_sha256",
        "hypothesis_sha256", "p_entailment", "p_neutral", "p_contradiction",
    }
    check(required_window_cols.issubset(windows.columns), "Window table contains required probability, identity and alignment columns")
    if not required_window_cols.issubset(windows.columns):
        print("Missing window columns:", sorted(required_window_cols - set(windows.columns)))
        print("Audit cannot verify tokenizer alignment without the required window columns.")
        return write_result(manifest, manifest_sha_before, checks_passed, checks_failed)

    check(set(passages["nli_record_id"].astype(str)) == feature_ids, "All passage records belong to known feature IDs")
    check(set(windows["nli_record_id"].astype(str)) == feature_ids, "All window records belong to known feature IDs")
    prob_cols = ["p_entailment", "p_neutral", "p_contradiction"]
    prob = windows[prob_cols].to_numpy(dtype=float)
    check(np.isfinite(prob).all(), "All window probabilities are finite")
    check((prob >= -1e-7).all() and (prob <= 1.0 + 1e-7).all(), "All window probabilities lie in [0,1]")
    check(np.allclose(prob.sum(axis=1), 1.0, atol=1e-5), "Each window's three probabilities sum to one")
    max_seq = int(manifest.get("max_sequence_length", 512))
    check((windows["max_seq_length"].astype(int) == max_seq).all(), "Window max-sequence metadata matches manifest")
    check((windows["nli_pair_tokens"].astype(int) <= windows["max_seq_length"].astype(int)).all(), "Every stored NLI pair fits the documented model sequence limit")
    check((windows["window_token_count"].astype(int) <= int(manifest.get("passage_window_tokens", 320))).all(), "Each premise window stays within the 320-token window contract")
    check((windows["window_end_token"].astype(int) - windows["window_start_token"].astype(int) == windows["window_token_count"].astype(int)).all(), "Window token lengths match stored token start/end offsets")
    key_cols = ["nli_record_id", "passage_index", "window_index"]
    check(not windows.duplicated(subset=key_cols).any(), "No duplicate record/passage/window identities")

    # Independently check all row metadata and link it to source IDs.
    all_metadata_ok = True
    for frame_name, frame in (("passage", passages), ("window", windows)):
        for r in frame.itertuples(index=False):
            rid = str(r.nli_record_id)
            src = source_by_rid.get(rid)
            if src is None:
                all_metadata_ok = False
                break
            if (
                norm(r.language).upper() != norm(src.language).upper()
                or norm(r.query_id) != norm(src.query_id)
                or norm(r.sentence_id) != norm(src.sentence_id)
                or norm(r.query_key) != norm(src.query_key)
                or norm(r.context_group_id) != norm(src.context_group_id)
                or int(r.outer_fold) != int(src.outer_fold)
            ):
                issues.append(f"{frame_name} metadata mismatch for record {rid}")
                all_metadata_ok = False
                break
    check(all_metadata_ok, "Passage/window identity metadata and fold assignments match source records")

    print("\n--- 4. Independent tokenizer, passage/window alignment and aggregation recomputation ---")
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_ID,
            revision=MODEL_REVISION,
            use_fast=True,
            trust_remote_code=False,
            local_files_only=True,
        )
        check(getattr(tokenizer, "is_fast", False), "Pinned tokenizer is fast and loaded from local cache only")
    except Exception as exc:
        check(False, f"Pinned tokenizer can be loaded from local cache without network access: {exc}")
        return write_result(manifest, manifest_sha_before, checks_passed, checks_failed)

    passages_by_group = {
        (str(rid), int(pidx)): group.copy()
        for (rid, pidx), group in passages.groupby([passages["nli_record_id"].astype(str), passages["passage_index"].astype(int)], sort=False)
    }
    windows_by_group = {
        (str(rid), int(pidx)): group.copy()
        for (rid, pidx), group in windows.groupby([windows["nli_record_id"].astype(str), windows["passage_index"].astype(int)], sort=False)
    }
    passage_by_id = {str(rid): group.copy() for rid, group in passages.groupby(passages["nli_record_id"].astype(str), sort=False)}
    windows_by_id = {str(rid): group.copy() for rid, group in windows.groupby(windows["nli_record_id"].astype(str), sort=False)}
    features_by_id = {str(r.nli_record_id): r for r in features.itertuples(index=False)}

    alignment_errors: list[str] = []
    aggregation_errors: list[str] = []
    total_passage_checks = 0
    for i, (rid, src) in enumerate(source_by_rid.items(), start=1):
        candidate = str(src.sentence).strip()
        try:
            context_texts = parse_context(src.context_json, rid)
            cand_tokens = len(tokenizer(candidate, add_special_tokens=False, truncation=False)["input_ids"])
        except Exception as exc:
            alignment_errors.append(f"{rid}: candidate/context tokenization error: {exc}")
            continue

        feature = features_by_id.get(rid)
        p_rows = passage_by_id.get(rid)
        w_rows = windows_by_id.get(rid)
        if feature is None or p_rows is None or w_rows is None:
            alignment_errors.append(f"{rid}: missing feature/passage/window group")
            continue
        if int(getattr(feature, "nli_sentence_token_count")) != cand_tokens:
            alignment_errors.append(f"{rid}: candidate token-count mismatch")
        if int(getattr(feature, "nli_total_windows")) != len(w_rows):
            alignment_errors.append(f"{rid}: nli_total_windows mismatch")

        # Recompute the three NLI passage max/mean summaries from the window scores.
        for pidx in range(5):
            total_passage_checks += 1
            p_row_frame = passages_by_group.get((rid, pidx))
            w_group = windows_by_group.get((rid, pidx))
            if p_row_frame is None or len(p_row_frame) != 1 or w_group is None or w_group.empty:
                alignment_errors.append(f"{rid}/p{pidx}: missing/non-unique passage row or windows")
                continue
            p_row = p_row_frame.iloc[0]
            passage_text = context_texts[pidx]
            enc = tokenizer(passage_text, add_special_tokens=False, truncation=False, return_offsets_mapping=True)
            offsets = [(int(a), int(b)) for a, b in enc["offset_mapping"] if int(b) > int(a)]
            token_count = len(offsets)
            if token_count == 0:
                alignment_errors.append(f"{rid}/p{pidx}: no token offsets")
                continue
            if int(p_row["passage_token_count"]) != token_count:
                alignment_errors.append(f"{rid}/p{pidx}: source passage token-count mismatch")
            if int(p_row["passage_char_count"]) != len(passage_text):
                alignment_errors.append(f"{rid}/p{pidx}: passage character-count mismatch")
            if int(p_row["candidate_token_count"]) != cand_tokens:
                alignment_errors.append(f"{rid}/p{pidx}: candidate token count in passage row mismatch")
            if int(p_row["window_count"]) != len(w_group):
                alignment_errors.append(f"{rid}/p{pidx}: window_count metadata mismatch")
            ordered_windows = w_group.sort_values("window_index")
            observed_indexes = ordered_windows["window_index"].astype(int).tolist()
            if observed_indexes != list(range(len(observed_indexes))):
                alignment_errors.append(f"{rid}/p{pidx}: window indices are not contiguous from zero")
            coverage = np.zeros(token_count, dtype=np.int16)
            window_probabilities_by_class: dict[str, np.ndarray] = {}
            for cls in NLI_CLASSES:
                window_probabilities_by_class[cls] = ordered_windows[f"p_{cls}"].to_numpy(dtype=float)
            for _, win in ordered_windows.iterrows():
                try:
                    s = int(win["window_start_token"])
                    e = int(win["window_end_token"])
                    cs = int(win["context_char_start"])
                    ce = int(win["context_char_end"])
                    wi = int(win["window_index"])
                    if not (0 <= s < e <= token_count):
                        alignment_errors.append(f"{rid}/p{pidx}/w{wi}: invalid token interval")
                        continue
                    if (cs, ce) != (offsets[s][0], offsets[e - 1][1]):
                        alignment_errors.append(f"{rid}/p{pidx}/w{wi}: character/token offsets differ")
                        continue
                    premise_chunk = passage_text[cs:ce]
                    if sha256_text(premise_chunk) != str(win["premise_sha256"]):
                        alignment_errors.append(f"{rid}/p{pidx}/w{wi}: premise hash mismatch")
                    if sha256_text(candidate) != str(win["hypothesis_sha256"]):
                        alignment_errors.append(f"{rid}/p{pidx}/w{wi}: candidate hypothesis hash mismatch")
                    if (e - s) != int(win["window_token_count"]):
                        alignment_errors.append(f"{rid}/p{pidx}/w{wi}: stored window token count mismatch")
                    pair_len = len(tokenizer(premise_chunk, candidate, add_special_tokens=True, truncation=False, padding=False)["input_ids"])
                    if pair_len != int(win["nli_pair_tokens"]):
                        alignment_errors.append(f"{rid}/p{pidx}/w{wi}: independently tokenized pair length mismatch")
                    if pair_len > int(win["max_seq_length"]):
                        alignment_errors.append(f"{rid}/p{pidx}/w{wi}: NLI pair exceeds its sequence limit")
                    coverage[s:e] += 1
                except Exception as exc:
                    alignment_errors.append(f"{rid}/p{pidx}: window verification error: {exc}")
            if np.any(coverage == 0):
                alignment_errors.append(f"{rid}/p{pidx}: one or more passage tokens are uncovered")
            for cls in NLI_CLASSES:
                vals = window_probabilities_by_class[cls]
                expected_max = float(vals.max())
                expected_mean = float(vals.mean())
                if abs(float(p_row[f"nli_passage_{cls}_max_window"]) - expected_max) > 1e-6:
                    aggregation_errors.append(f"{rid}/p{pidx}: passage {cls} max-window aggregate mismatch")
                if abs(float(p_row[f"nli_passage_{cls}_mean_window"]) - expected_mean) > 1e-6:
                    aggregation_errors.append(f"{rid}/p{pidx}: passage {cls} mean-window aggregate mismatch")

        # Recompute top-level feature summaries from five passage maxima.
        ordered_passages = p_rows.sort_values("passage_index")
        expected_passage_tokens = int(ordered_passages["passage_token_count"].astype(int).sum())
        if int(feature.nli_total_passage_tokens) != expected_passage_tokens:
            alignment_errors.append(f"{rid}: total passage token count mismatch")
        for cls in NLI_CLASSES:
            values = ordered_passages[f"nli_passage_{cls}_max_window"].to_numpy(dtype=float)
            ranked = np.sort(values)[::-1]
            expected_stats = {
                f"nli_{cls}_max": float(ranked[0]),
                f"nli_{cls}_mean": float(values.mean()),
                f"nli_{cls}_top2_mean": float(ranked[:2].mean()),
                f"nli_{cls}_min": float(values.min()),
                f"nli_{cls}_std": float(values.std(ddof=0)),
            }
            for col, value in expected_stats.items():
                if abs(float(getattr(feature, col)) - value) > 1e-6:
                    aggregation_errors.append(f"{rid}: {col} does not match independent recomputation")
        if i % 100 == 0 or i == len(source_by_rid):
            print(f"  Recomputed alignment/aggregation for {i}/{len(source_by_rid)} sentence records...")

    check(not alignment_errors, f"Tokenizer/context/window audit passes for all records and {total_passage_checks} passages")
    if alignment_errors:
        print(f"    Alignment issues: {len(alignment_errors)}; first examples:")
        for item in alignment_errors[:8]:
            print("      -", item)
    check(not aggregation_errors, "Passage max/mean and all 15 sentence-level features independently recompute")
    if aggregation_errors:
        print(f"    Aggregation issues: {len(aggregation_errors)}; first examples:")
        for item in aggregation_errors[:8]:
            print("      -", item)

    # Ensure fold assignments match not only counts but every record key.
    feature_fold_map = {
        identity_key(r.language, r.query_id, r.sentence_id): int(r.outer_fold)
        for r in features.itertuples(index=False)
    }
    source_fold_map = {
        identity_key(r.language, r.query_id, r.sentence_id): int(r.outer_fold)
        for r in joined.itertuples(index=False)
    }
    check(feature_fold_map == source_fold_map, "All feature rows are attached to their canonical frozen outer-test fold")
    test_partition_ok = True
    for fold in range(5):
        fold_source_keys = {k for k, f in source_fold_map.items() if f == fold}
        if len(fold_source_keys) != FOLD_ROWS[fold]:
            test_partition_ok = False
        for other_fold in range(5):
            if other_fold != fold and fold_source_keys & {k for k, f in source_fold_map.items() if f == other_fold}:
                test_partition_ok = False
    check(test_partition_ok and sum(FOLD_ROWS.values()) == len(source_fold_map) == 1352, "Five held-out folds partition all 1,352 canonical sentence identities exactly once")

    return write_result(manifest, manifest_sha_before, checks_passed, checks_failed)


def write_result(manifest: dict[str, Any], manifest_sha_before: str, passed: int, failed: int) -> int:
    # A report is written for traceability. On failure, do not change the source manifest status.
    # On pass, only the manifest's audit status/report pointers are updated; parquet files are untouched.
    ok = failed == 0 and not issues
    report = {
        "experiment_id": "EXP3_FAJC_NLI_ROUTER_V1_2_OUTER_TEST_AUDIT",
        "status": "PASS" if ok else "FAIL",
        "feature_directory": str(OUTPUT_DIR.resolve()),
        "source_manifest_sha256_before_audit": manifest_sha_before,
        "pinned_model_id": MODEL_ID,
        "pinned_model_revision": MODEL_REVISION,
        "checks_passed": passed,
        "checks_failed": failed,
        "problems": issues,
        "gold_label_columns_loaded": False,
        "outer_test_labels_or_predictions_used_for_routing_or_tuning": False,
        "nli_inference_performed_by_auditor": False,
        "verifier_calls_made_by_auditor": False,
        "performance_metrics_calculated_by_auditor": False,
    }
    json_path = OUTPUT_DIR / AUDIT_JSON_NAME
    md_path = OUTPUT_DIR / AUDIT_MD_NAME
    try:
        atomic_json(json_path, report)
        md_lines = [
            "# FAJC Outer-Test NLI Feature Independent Audit",
            "",
            f"- Status: **{report['status']}**",
            f"- Checks passed: {passed}",
            f"- Checks failed: {failed}",
            f"- Feature directory: `{OUTPUT_DIR.resolve()}`",
            "- Gold-label columns were not loaded.",
            "- The auditor performed no NLI inference or verifier calls.",
            "- All 15 sentence-level NLI features were independently recomputed from passage scores.",
            "- Tokenizer offsets, passage/window hashes, pair token counts, and context token coverage were checked.",
            "",
        ]
        if issues:
            md_lines.extend(["## Issues", ""] + [f"- {item}" for item in issues])
        md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        print("\n--- Audit report ---")
        print(f"JSON: {json_path.resolve()}")
        print(f"Markdown: {md_path.resolve()}")
        if ok:
            manifest_path = OUTPUT_DIR / "nli_feature_manifest.json"
            current_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            current_manifest["status"] = "OUTER_TEST_FEATURES_AUDITED_PASS"
            current_manifest["independent_audit_status"] = "PASS"
            current_manifest["independent_audit_json"] = AUDIT_JSON_NAME
            current_manifest["independent_audit_json_sha256"] = sha256_file(json_path)
            current_manifest["independent_audit_markdown"] = AUDIT_MD_NAME
            manifest_path.write_text(json.dumps(current_manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
            print("Manifest updated to OUTER_TEST_FEATURES_AUDITED_PASS; parquet artifacts were not changed.")
            print("\n" + "=" * 96)
            print(f"AUDIT PASS: {passed} checks passed; no issues found.")
            print("No model inference, verifier calls, or performance metrics were performed.")
            return 0
        print("\n" + "=" * 96)
        print(f"AUDIT FAIL: {failed} checks failed or {len(issues)} issue(s) recorded.")
        print("The feature manifest was not marked audited; do not route or call verifiers.")
        return 1
    except Exception as exc:
        print(f"Could not write audit report/update manifest: {exc}")
        print("Audit result before report-write failure:", report["status"])
        return 2


if __name__ == "__main__":
    if Path.cwd().resolve() != ROOT.resolve():
        print("Run this script from the project root so the frozen relative paths resolve correctly.")
        raise SystemExit(2)
    raise SystemExit(main())
