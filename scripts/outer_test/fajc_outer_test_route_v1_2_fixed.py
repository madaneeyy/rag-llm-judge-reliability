#!/usr/bin/env python3
"""Apply the frozen FAJC NLI routers to audited outer-test features.

Modes:
  --preflight-only : validate inputs, provenance, frozen policies and router classes only
  --run            : score the audited outer-test feature rows and write a new routing artifact

This script deliberately does not load gold labels, baseline predictions, or verifier outputs.
It does not call the specialist verifiers and does not calculate performance metrics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

ROOT = Path.cwd()
FEATURE_DIR = Path("experiments/runs/fajc_rag/outer_test_nli_features_v1_2")
FEATURE_MANIFEST = FEATURE_DIR / "nli_feature_manifest.json"
FEATURE_AUDIT = FEATURE_DIR / "nli_outer_test_independent_audit.json"
FEATURE_FILE_DEFAULT = FEATURE_DIR / "nli_features.parquet"
CANONICAL = Path("data/processed/memerag_ext_canonical.parquet")
QUERY_INDEX = Path("data/processed/memerag_ext_query_index.parquet")
SPLIT_ASSIGNMENTS = Path("splits/memerag_ext_nested_assignments.parquet")
SPLIT_MANIFEST = Path("splits/memerag_ext_nested_manifest.json")
DEV_CAL = Path("experiments/runs/fajc_rag/development/fajc_development_calibration.parquet")
DEV_FEATURE_DIR = Path("experiments/runs/fajc_rag/router_v1_2_nli")
DEV_FEATURE_MANIFEST = DEV_FEATURE_DIR / "nli_feature_manifest.json"
DEV_FEATURE_AUDIT = DEV_FEATURE_DIR / "nli_features_independent_audit.json"
POLICY_DIR = Path("experiments/runs/fajc_rag/router_v1_2_nli_calibration_policy")
CAL_AUDIT = POLICY_DIR / "nli_router_calibration_independent_audit.json"
OUTPUT_DIR = Path("experiments/runs/fajc_rag/outer_test_routing_v1_2")

EXPECTED_DEV_CAL_SHA256 = "a9269f7d7071dd3ee3b3d7e919d29d7ff8df6e18f8db435629ce8c64f9714511"
EXPECTED_DEV_FEATURE_SHA256 = "55daa2b39a29a9884510258a51f90a58131e0a6927d339e822049b6c5b2d5b92"
EXPECTED_MODEL_ID = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
EXPECTED_MODEL_REVISION = "8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c"
EXPECTED_THRESHOLDS = {0: 0.52, 1: 0.34, 2: 0.40, 3: 0.38, 4: 0.36}
EXPECTED_FOLD_ROWS = {0: 274, 1: 277, 2: 271, 3: 261, 4: 269}
EXPECTED_FEATURES = [
    f"nli_{cls}_{stat}"
    for cls in ("entailment", "neutral", "contradiction")
    for stat in ("max", "mean", "top2_mean", "min", "std")
]
EXPECTED_ROUTING_RULE = (
    "if max(P_ANI,P_CON) >= threshold route to argmax(ANI,CON); otherwise NONE"
)
ID_TO_LABEL = {0: "ANI", 1: "CON", 2: "NONE"}
KEY_COLS = ("language", "query_id", "sentence_id")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def norm(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    out = str(value).strip()
    if out.endswith(".0") and out[:-2].lstrip("-").isdigit():
        out = out[:-2]
    return out


def sentence_key(language: Any, query_id: Any, sentence_id: Any) -> tuple[str, str, str]:
    return (norm(language).upper(), norm(query_id), norm(sentence_id))


def query_key(language: Any, query_id: Any) -> tuple[str, str]:
    return (norm(language).upper(), norm(query_id))


def check(condition: bool, message: str, errors: list[str]) -> None:
    print(f"  [{'PASS' if condition else 'FAIL'}] {message}")
    if not condition:
        errors.append(message)


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return payload


def all_string_values(obj: Any) -> set[str]:
    values: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str):
                values.add(k)
            values.update(all_string_values(v))
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            values.update(all_string_values(v))
    elif isinstance(obj, str):
        values.add(obj)
    return values


def get_feature_path(manifest: dict[str, Any]) -> Path:
    name = manifest.get("feature_file") or manifest.get("features_file") or "nli_features.parquet"
    path = Path(name)
    return path if path.is_absolute() else FEATURE_DIR / path


def normalize_classifier_class(value: Any) -> str:
    if isinstance(value, (int, np.integer)):
        if int(value) not in ID_TO_LABEL:
            raise ValueError(f"Unexpected numeric classifier class: {value!r}")
        return ID_TO_LABEL[int(value)]
    text = str(value).strip().upper()
    if text in {"ANI", "CON", "NONE"}:
        return text
    # A few sklearn serializers may retain numpy scalar types whose str is numeric.
    try:
        numeric = int(text)
        if str(numeric) == text and numeric in ID_TO_LABEL:
            return ID_TO_LABEL[numeric]
    except ValueError:
        pass
    raise ValueError(f"Unexpected classifier class value: {value!r}")


def load_and_check_fold_packages(errors: list[str]) -> dict[int, dict[str, Any]]:
    packages: dict[int, dict[str, Any]] = {}
    for fold, expected_threshold in EXPECTED_THRESHOLDS.items():
        folder = POLICY_DIR / f"outer_fold_{fold}"
        policy_path = folder / "frozen_routing_policy.json"
        router_path = folder / "nli_router.joblib"
        check(policy_path.is_file(), f"Fold {fold} frozen policy exists", errors)
        check(router_path.is_file(), f"Fold {fold} router package exists", errors)
        if not policy_path.is_file() or not router_path.is_file():
            continue
        try:
            policy = load_json(policy_path)
            package = joblib.load(router_path)
        except Exception as exc:
            errors.append(f"Fold {fold} could not load policy/router package: {exc}")
            print(f"  [FAIL] Fold {fold} policy/router package loads: {exc}")
            continue

        check(policy.get("outer_fold") == fold, f"Fold {fold} policy ID matches", errors)
        check(package.get("outer_fold") == fold, f"Fold {fold} router package ID matches", errors)
        check(float(policy.get("threshold", -999)) == expected_threshold,
              f"Fold {fold} threshold remains frozen at {expected_threshold:.2f}", errors)
        check(float(package.get("threshold", -999)) == expected_threshold,
              f"Fold {fold} router threshold matches frozen policy", errors)
        check(policy.get("routing_rule") == EXPECTED_ROUTING_RULE,
              f"Fold {fold} routing rule matches frozen contract", errors)
        check(package.get("routing_policy") == EXPECTED_ROUTING_RULE,
              f"Fold {fold} router package routing rule matches", errors)
        check(policy.get("outer_test_used") is False,
              f"Fold {fold} frozen policy records no outer-test use", errors)
        check(package.get("outer_test_used") is False,
              f"Fold {fold} router package records no outer-test use", errors)
        check(policy.get("features_sha256") == EXPECTED_DEV_FEATURE_SHA256,
              f"Fold {fold} policy points to audited DEV/CAL feature table", errors)
        check(package.get("feature_table_sha256") == EXPECTED_DEV_FEATURE_SHA256,
              f"Fold {fold} router points to audited DEV/CAL feature table", errors)
        check(list(policy.get("feature_columns", [])) == EXPECTED_FEATURES,
              f"Fold {fold} policy has exact frozen 15-feature order", errors)
        check(list(package.get("feature_columns", [])) == EXPECTED_FEATURES,
              f"Fold {fold} router has exact frozen 15-feature order", errors)

        classifier = package.get("classifier") if isinstance(package, dict) else None
        check(classifier is not None and callable(getattr(classifier, "predict_proba", None)),
              f"Fold {fold} package contains a predict_proba classifier", errors)
        if classifier is not None and callable(getattr(classifier, "predict_proba", None)):
            try:
                classes = [normalize_classifier_class(v) for v in classifier.classes_]
                classes_ok = len(classes) == 3 and set(classes) == {"ANI", "CON", "NONE"}
            except Exception as exc:
                classes = []
                classes_ok = False
                errors.append(f"Fold {fold} classifier classes invalid: {exc}")
            check(classes_ok, f"Fold {fold} classifier exposes ANI/CON/NONE classes", errors)
            if classes_ok:
                print(f"  class order from classifier: {classes}")

        packages[fold] = {
            "policy": policy,
            "policy_path": policy_path,
            "router_package": package,
            "router_path": router_path,
            "classifier": classifier,
            "classes": classes if classifier is not None and callable(getattr(classifier, "predict_proba", None)) else [],
            "policy_sha256": sha256_file(policy_path),
            "router_sha256": sha256_file(router_path),
        }
    return packages


def load_inputs(errors: list[str], require_output_absent: bool) -> tuple[pd.DataFrame | None, dict[str, Any] | None, dict[int, dict[str, Any]]]:
    required_paths = [
        FEATURE_MANIFEST, FEATURE_AUDIT, CANONICAL, QUERY_INDEX, SPLIT_ASSIGNMENTS,
        SPLIT_MANIFEST, DEV_CAL, DEV_FEATURE_MANIFEST, DEV_FEATURE_AUDIT, CAL_AUDIT,
    ]
    for path in required_paths:
        check(path.is_file(), f"Required input exists: {path}", errors)
    if any(not path.is_file() for path in required_paths):
        return None, None, {}

    if require_output_absent:
        check(not OUTPUT_DIR.exists(), f"New routing output directory is unused: {OUTPUT_DIR}", errors)

    try:
        feature_manifest = load_json(FEATURE_MANIFEST)
        feature_audit = load_json(FEATURE_AUDIT)
        split_manifest = load_json(SPLIT_MANIFEST)
        dev_manifest = load_json(DEV_FEATURE_MANIFEST)
        dev_audit = load_json(DEV_FEATURE_AUDIT)
        cal_audit = load_json(CAL_AUDIT)
    except Exception as exc:
        errors.append(f"Failed to parse a provenance JSON file: {exc}")
        print(f"  [FAIL] Provenance JSON parses: {exc}")
        return None, None, {}

    check(feature_manifest.get("status") == "OUTER_TEST_FEATURES_AUDITED_PASS",
          "Outer-test NLI manifest status is audited PASS", errors)
    check(feature_audit.get("status") == "PASS" and feature_audit.get("problems") == [],
          "Independent outer-test NLI audit passed with no problems", errors)
    # Match the provenance fields actually written by the independent outer-test
    # audit report. The report records its audit scope and embargo explicitly, but
    # it does not use a generic `outer_test_used` field.
    audit_provenance_ok = (
        feature_audit.get("gold_label_columns_loaded") is False
        and feature_audit.get("outer_test_labels_or_predictions_used_for_routing_or_tuning") is False
        and feature_audit.get("nli_inference_performed_by_auditor") is False
        and feature_audit.get("verifier_calls_made_by_auditor") is False
        and feature_audit.get("performance_metrics_calculated_by_auditor") is False
    )
    check(audit_provenance_ok,
          "Outer-test feature audit explicitly records label embargo and audit scope", errors)
    check(feature_manifest.get("model_id") == EXPECTED_MODEL_ID,
          "Outer-test NLI model ID is frozen", errors)
    check(feature_manifest.get("model_revision") == EXPECTED_MODEL_REVISION,
          "Outer-test NLI revision is frozen", errors)
    check(feature_manifest.get("gold_labels_used_for_feature_extraction") is False,
          "Outer-test features were extracted without gold labels", errors)
    check(feature_manifest.get("features_include_gold_labels") is False,
          "Outer-test feature artifact excludes gold-label values", errors)
    check(feature_manifest.get("outer_test_labels_or_predictions_used") is False,
          "Outer-test feature extraction did not use test labels or predictions", errors)
    check(feature_manifest.get("feature_columns") == EXPECTED_FEATURES,
          "Outer-test feature manifest preserves the exact 15-feature definition", errors)

    check(split_manifest.get("status") == "PASS", "Nested split manifest status is PASS", errors)
    check(split_manifest.get("dataset") == "MEMERAG-EXT", "Nested split manifest dataset matches", errors)
    check(split_manifest.get("seed") == 42 and split_manifest.get("n_folds") == 5,
          "Nested split manifest has the frozen seed/fold count", errors)
    check(dev_audit.get("status") == "PASS" and dev_audit.get("problems") == [],
          "Development NLI feature audit remains PASS", errors)
    check(dev_manifest.get("feature_file_sha256") == EXPECTED_DEV_FEATURE_SHA256,
          "Development NLI feature hash matches the router packages", errors)
    check(cal_audit.get("status") == "PASS" and cal_audit.get("problems") == [],
          "Frozen calibration-policy audit remains PASS", errors)
    check(cal_audit.get("outer_test_used_by_audit") is False,
          "Frozen calibration-policy audit did not use outer-test data", errors)
    check(cal_audit.get("source_artifact_sha256") == EXPECTED_DEV_CAL_SHA256,
          "Calibration audit references the frozen DEV/CAL source", errors)

    feature_path = get_feature_path(feature_manifest)
    check(feature_path.is_file(), f"Outer-test feature parquet exists: {feature_path}", errors)
    if not feature_path.is_file():
        return None, feature_manifest, {}

    feature_sha = sha256_file(feature_path)
    manifest_strings = all_string_values(feature_manifest)
    check(feature_sha in manifest_strings,
          "Outer-test feature parquet SHA-256 is recorded in the extraction manifest", errors)

    try:
        canonical = pd.read_parquet(CANONICAL, columns=list(KEY_COLS))
        qidx = pd.read_parquet(QUERY_INDEX, columns=["language", "query_id", "query_key", "context_group_id"])
        assignments = pd.read_parquet(SPLIT_ASSIGNMENTS, columns=["language", "query_id", "outer_fold"])
        features = pd.read_parquet(feature_path)
    except Exception as exc:
        errors.append(f"Failed to load identity/features tables: {exc}")
        print(f"  [FAIL] Identity/features tables load: {exc}")
        return None, feature_manifest, {}

    for table_name, frame in (("canonical", canonical), ("query index", qidx), ("split assignments", assignments)):
        missing_keys = set(KEY_COLS[:2]) - set(frame.columns)
        check(not missing_keys, f"{table_name} includes language/query identity", errors)

    key_set = {
        sentence_key(row.language, row.query_id, row.sentence_id)
        for row in canonical.itertuples(index=False)
    }
    feature_key_list = [
        sentence_key(row.language, row.query_id, row.sentence_id)
        for row in features.itertuples(index=False)
    ]
    feature_keys = set(feature_key_list)
    check(len(canonical) == 1352 and len(key_set) == 1352,
          "Canonical source has 1,352 unique sentence identities", errors)
    check(len(features) == 1352 and len(feature_keys) == 1352,
          "Audited outer-test features have 1,352 unique sentence identities", errors)
    check(feature_keys == key_set, "Feature identities exactly match canonical text identities", errors)

    qidx_map: dict[tuple[str, str], tuple[str, str]] = {}
    for row in qidx.itertuples(index=False):
        qkey = query_key(row.language, row.query_id)
        qidx_map[qkey] = (norm(row.query_key), norm(row.context_group_id))
    split_map: dict[tuple[str, str], int] = {}
    for row in assignments.itertuples(index=False):
        qkey = query_key(row.language, row.query_id)
        if qkey in split_map:
            errors.append(f"Duplicate split assignment for query {qkey}")
        split_map[qkey] = int(row.outer_fold)
    check(len(qidx_map) == 750, "Query index has 750 unique language/query keys", errors)
    check(len(split_map) == 750, "Split assignments have 750 unique language/query keys", errors)
    check(set(qidx_map) == set(split_map), "Query-index and split-assignment identities match", errors)

    feature_columns = set(features.columns)
    missing_features = set(EXPECTED_FEATURES) - feature_columns
    check(not missing_features, "Feature table contains all 15 frozen feature columns", errors)
    label_like = [
        col for col in features.columns
        if any(token in col.lower() for token in (
            "gold_", "gold", "factuality", "router_target", "verdict", "label", "outcome"
        ))
    ]
    check(not label_like, f"Feature table contains no label-like columns{': ' + str(label_like) if label_like else ''}", errors)

    fold_col = "outer_fold" if "outer_fold" in features.columns else (
        "outer_evaluation_fold" if "outer_evaluation_fold" in features.columns else None
    )
    check(fold_col is not None, "Feature table contains an outer-fold column", errors)
    if fold_col is None:
        return features, feature_manifest, {}

    expected_fold_by_key: dict[tuple[str, str, str], int] = {}
    for row in canonical.itertuples(index=False):
        qk = query_key(row.language, row.query_id)
        if qk not in split_map:
            errors.append(f"Canonical query has no split assignment: {qk}")
            continue
        expected_fold_by_key[sentence_key(row.language, row.query_id, row.sentence_id)] = split_map[qk]

    actual_fold_by_key: dict[tuple[str, str, str], int] = {}
    for row in features.itertuples(index=False):
        k = sentence_key(row.language, row.query_id, row.sentence_id)
        actual_fold_by_key[k] = int(getattr(row, fold_col))
        if k in expected_fold_by_key and actual_fold_by_key[k] != expected_fold_by_key[k]:
            errors.append(f"Feature fold mismatch for identity {k}")
    check(not any("Feature fold mismatch" in e for e in errors),
          "Every feature row is assigned to its canonical frozen outer fold", errors)
    check(set(actual_fold_by_key) == set(expected_fold_by_key),
          "Feature fold mapping covers all canonical identities", errors)

    fold_counts = Counter(actual_fold_by_key.values())
    for fold, expected_n in EXPECTED_FOLD_ROWS.items():
        check(fold_counts.get(fold, 0) == expected_n,
              f"Outer fold {fold} feature count is {expected_n}", errors)

    packages = load_and_check_fold_packages(errors)
    return features, feature_manifest, packages


def route_predictions(features: pd.DataFrame, packages: dict[int, dict[str, Any]], errors: list[str]) -> pd.DataFrame:
    fold_col = "outer_fold" if "outer_fold" in features.columns else "outer_evaluation_fold"
    output_rows: list[dict[str, Any]] = []

    if features[EXPECTED_FEATURES].isna().any().any():
        errors.append("NLI feature matrix contains null feature values")
    if not np.isfinite(features[EXPECTED_FEATURES].to_numpy(dtype=float)).all():
        errors.append("NLI feature matrix contains non-finite feature values")
    if errors:
        return pd.DataFrame()

    for fold in range(5):
        subset = features.loc[features[fold_col].astype(int).eq(fold)].copy()
        if fold not in packages:
            errors.append(f"No verified router package for fold {fold}")
            continue
        package = packages[fold]
        classifier = package["classifier"]
        ordered_classes = package["classes"]
        index_for_label = {label: idx for idx, label in enumerate(ordered_classes)}
        X = subset[EXPECTED_FEATURES].astype(float)
        raw_prob = classifier.predict_proba(X)
        if raw_prob.shape != (len(subset), 3):
            errors.append(f"Fold {fold} classifier returned unexpected probability shape {raw_prob.shape}")
            continue
        # sklearn orders columns according to classifier.classes_; reorder semantically to ANI, CON, NONE.
        probs = raw_prob[:, [index_for_label["ANI"], index_for_label["CON"], index_for_label["NONE"]]]
        if not np.isfinite(probs).all() or (probs < -1e-8).any() or (probs > 1 + 1e-8).any():
            errors.append(f"Fold {fold} classifier returned invalid probabilities")
            continue
        if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-6):
            errors.append(f"Fold {fold} probability rows do not sum to one")
            continue

        threshold = float(package["policy"]["threshold"])
        special = probs[:, :2]
        max_special = special.max(axis=1)
        special_class = special.argmax(axis=1)  # argmax tie selects ANI, matching frozen rule
        route = np.full(len(subset), "NONE", dtype=object)
        use_special = max_special >= threshold
        route[use_special & (special_class == 0)] = "ANI"
        route[use_special & (special_class == 1)] = "CON"

        for row_num, (idx, row) in enumerate(subset.iterrows()):
            output_rows.append({
                "outer_fold": int(fold),
                "language": norm(row["language"]).upper(),
                "query_id": norm(row["query_id"]),
                "sentence_id": int(row["sentence_id"]),
                "query_key": norm(row["query_key"]) if "query_key" in subset.columns else "",
                "context_group_id": norm(row["context_group_id"]) if "context_group_id" in subset.columns else "",
                "nli_record_id": norm(row["nli_record_id"]) if "nli_record_id" in subset.columns else "",
                "p_ani": float(probs[row_num, 0]),
                "p_con": float(probs[row_num, 1]),
                "p_none": float(probs[row_num, 2]),
                "max_special_probability": float(max_special[row_num]),
                "frozen_threshold": threshold,
                "routing_decision": str(route[row_num]),
                "route_reason": "below_threshold" if not use_special[row_num] else "specialist_threshold_met",
                "policy_sha256": package["policy_sha256"],
                "router_sha256": package["router_sha256"],
                "nli_record_id_source_row_index": int(idx),
            })

    out = pd.DataFrame(output_rows)
    if errors:
        return out

    expected_keys = {
        sentence_key(row.language, row.query_id, row.sentence_id)
        for row in features.itertuples(index=False)
    }
    observed_keys = {
        sentence_key(row.language, row.query_id, row.sentence_id)
        for row in out.itertuples(index=False)
    }
    if len(out) != 1352 or len(observed_keys) != 1352 or observed_keys != expected_keys:
        errors.append("Routing output identities do not exactly match all 1,352 feature identities")
    if out.duplicated(subset=["language", "query_id", "sentence_id"]).any():
        errors.append("Routing output contains duplicate sentence identities")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight-only", action="store_true", help="Validate all routing inputs without predictions or writes.")
    mode.add_argument("--run", action="store_true", help="Apply frozen classifiers and write a new label-free routing artifact.")
    args = parser.parse_args()

    print("=" * 90)
    print("FAJC OUTER-TEST ROUTING v1.2")
    print("Frozen classifiers/thresholds; no gold labels; no verifier calls; no performance metrics")
    print(f"Working directory: {Path.cwd()}")
    print("=" * 90)

    errors: list[str] = []
    features, feature_manifest, packages = load_inputs(errors, require_output_absent=True)

    if args.preflight_only:
        print("\n" + "=" * 90)
        if errors:
            print(f"PREFLIGHT FAIL: {len(errors)} issue(s). No predictions made and no files written.")
            for item in errors[:30]:
                print(" -", item)
            return 1
        print("PREFLIGHT PASS. No routing predictions generated; no files written.")
        print(f"Next command, after reviewing this output: python .\\fajc_outer_test_route_v1_2.py --run")
        return 0

    if errors or features is None or feature_manifest is None or len(packages) != 5:
        print("\nRUN BLOCKED: preflight checks failed; no predictions will be written.")
        for item in errors[:30]:
            print(" -", item)
        return 1

    print("\n--- Applying the frozen fold-specific classifiers ---")
    routing = route_predictions(features, packages, errors)
    if errors:
        print("\nROUTING FAILED; no output directory will be committed.")
        for item in errors[:30]:
            print(" -", item)
        return 1

    # Defensive check that the model decisions contain no label/metric fields.
    forbidden_output_columns = [
        col for col in routing.columns
        if any(term in col.lower() for term in ("gold", "factuality", "verdict", "router_target", "accuracy", "f1", "miss_rate"))
    ]
    if forbidden_output_columns:
        print("Output schema unexpectedly contains forbidden columns:", forbidden_output_columns)
        return 1

    route_counts: dict[str, dict[str, int]] = {}
    for fold in range(5):
        sub = routing[routing["outer_fold"].eq(fold)]
        route_counts[str(fold)] = {k: int(v) for k, v in sub["routing_decision"].value_counts().to_dict().items()}
        print(f"Fold {fold}: {len(sub)} rows; routing decisions={route_counts[str(fold)]}; threshold={EXPECTED_THRESHOLDS[fold]:.2f}")

    output_parent = OUTPUT_DIR.parent
    output_parent.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix=f".{OUTPUT_DIR.name}.tmp-", dir=output_parent))
    try:
        parquet_path = temp_dir / "outer_test_routing.parquet"
        routing.to_parquet(parquet_path, index=False, engine="pyarrow")
        manifest = {
            "experiment_id": "EXP4_FAJC_OUTER_TEST_ROUTING_V1_2",
            "status": "OUTER_TEST_ROUTING_GENERATED_PENDING_INDEPENDENT_AUDIT",
            "mode": "outer_test",
            "created_by": Path(__file__).name,
            "source_feature_dir": str(FEATURE_DIR.resolve()),
            "source_feature_file": str(get_feature_path(feature_manifest).resolve()),
            "source_feature_sha256": sha256_file(get_feature_path(feature_manifest)),
            "source_feature_manifest_sha256": sha256_file(FEATURE_MANIFEST),
            "source_feature_audit_sha256": sha256_file(FEATURE_AUDIT),
            "development_source_sha256": EXPECTED_DEV_CAL_SHA256,
            "development_feature_sha256": EXPECTED_DEV_FEATURE_SHA256,
            "split_assignments_sha256": sha256_file(SPLIT_ASSIGNMENTS),
            "split_manifest_sha256": sha256_file(SPLIT_MANIFEST),
            "n_queries": 750,
            "n_sentence_rows": int(len(routing)),
            "fold_row_counts": {str(k): int(v) for k, v in routing["outer_fold"].value_counts().sort_index().items()},
            "frozen_thresholds": {str(k): float(v) for k, v in EXPECTED_THRESHOLDS.items()},
            "routing_rule": EXPECTED_ROUTING_RULE,
            "class_probability_order": ["ANI", "CON", "NONE"],
            "features_include_gold_labels": False,
            "gold_label_columns_loaded": False,
            "gold_labels_used_for_routing": False,
            "outer_test_labels_or_predictions_used": False,
            "specialist_verifier_calls_made": False,
            "performance_metrics_calculated": False,
            "routing_decision_counts_by_fold": route_counts,
            "fold_packages": {
                str(fold): {
                    "threshold": float(packages[fold]["policy"]["threshold"]),
                    "policy_sha256": packages[fold]["policy_sha256"],
                    "router_sha256": packages[fold]["router_sha256"],
                }
                for fold in sorted(packages)
            },
            "output_file": parquet_path.name,
            "output_file_sha256": sha256_file(parquet_path),
            "output_columns": list(routing.columns),
        }
        (temp_dir / "routing_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        if OUTPUT_DIR.exists():
            raise FileExistsError(f"Output directory unexpectedly appeared: {OUTPUT_DIR}")
        temp_dir.rename(OUTPUT_DIR)
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise

    print("\n" + "=" * 90)
    print(f"Routing artifact created: {OUTPUT_DIR.resolve()}")
    print(f"Routing rows: {len(routing)}")
    print("Manifest status: OUTER_TEST_ROUTING_GENERATED_PENDING_INDEPENDENT_AUDIT")
    print("No labels were loaded; no verifier calls or performance metrics were performed.")
    print("Do not call specialist verifiers until the separate routing audit passes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
