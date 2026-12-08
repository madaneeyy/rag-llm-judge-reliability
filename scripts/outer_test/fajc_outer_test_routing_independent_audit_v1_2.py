#!/usr/bin/env python3
"""Independent audit of FAJC-RAG outer-test routing artifact v1.2.

Uses no gold-label columns, does not call NLI or verifier models, and computes no
performance metrics. Recomputes the saved classifier probabilities from the
frozen fold classifiers and checks the routing rule and artifact provenance.

Writes a JSON/Markdown audit report inside the existing routing directory. If
all checks pass, it changes only routing_manifest.json status/audit pointers;
the routing parquet and frozen models are not modified.
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

ROOT = Path.cwd()
ROUTE_DIR = Path("experiments/runs/fajc_rag/outer_test_routing_v1_2")
ROUTE_MANIFEST_PATH = ROUTE_DIR / "routing_manifest.json"
ROUTE_PARQUET_DEFAULT = ROUTE_DIR / "outer_test_routing.parquet"
ROUTE_AUDIT_JSON = ROUTE_DIR / "routing_independent_audit.json"
ROUTE_AUDIT_MD = ROUTE_DIR / "routing_independent_audit.md"

FEATURE_DIR = Path("experiments/runs/fajc_rag/outer_test_nli_features_v1_2")
FEATURE_MANIFEST_PATH = FEATURE_DIR / "nli_feature_manifest.json"
FEATURE_AUDIT_PATH = FEATURE_DIR / "nli_outer_test_independent_audit.json"
FEATURE_PARQUET_DEFAULT = FEATURE_DIR / "nli_features.parquet"

CANONICAL = Path("data/processed/memerag_ext_canonical.parquet")
QUERY_INDEX = Path("data/processed/memerag_ext_query_index.parquet")
SPLIT_ASSIGNMENTS = Path("splits/memerag_ext_nested_assignments.parquet")
SPLIT_MANIFEST_PATH = Path("splits/memerag_ext_nested_manifest.json")
DEV_CAL = Path("experiments/runs/fajc_rag/development/fajc_development_calibration.parquet")
DEV_FEATURE_DIR = Path("experiments/runs/fajc_rag/router_v1_2_nli")
DEV_FEATURE_MANIFEST_PATH = DEV_FEATURE_DIR / "nli_feature_manifest.json"
DEV_FEATURE_AUDIT_PATH = DEV_FEATURE_DIR / "nli_features_independent_audit.json"
POLICY_DIR = Path("experiments/runs/fajc_rag/router_v1_2_nli_calibration_policy")
CAL_AUDIT_PATH = POLICY_DIR / "nli_router_calibration_independent_audit.json"

EXPECTED_DEV_CAL_SHA256 = "a9269f7d7071dd3ee3b3d7e919d29d7ff8df6e18f8db435629ce8c64f9714511"
EXPECTED_DEV_FEATURE_SHA256 = "55daa2b39a29a9884510258a51f90a58131e0a6927d339e822049b6c5b2d5b92"
EXPECTED_FEATURE_MODEL_ID = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
EXPECTED_FEATURE_MODEL_REVISION = "8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c"
EXPECTED_THRESHOLDS = {0: 0.52, 1: 0.34, 2: 0.40, 3: 0.38, 4: 0.36}
EXPECTED_FOLD_ROWS = {0: 274, 1: 277, 2: 271, 3: 261, 4: 269}
EXPECTED_ROUTING_RULE = "if max(P_ANI,P_CON) >= threshold route to argmax(ANI,CON); otherwise NONE"
EXPECTED_FEATURES = [
    f"nli_{cls}_{stat}"
    for cls in ("entailment", "neutral", "contradiction")
    for stat in ("max", "mean", "top2_mean", "min", "std")
]
LABELS = ("ANI", "CON", "NONE")
KEY_COLS = ("language", "query_id", "sentence_id")

issues: list[str] = []
checks_passed = 0


def check(condition: bool, message: str) -> None:
    global checks_passed
    print(f"  [{'PASS' if condition else 'FAIL'}] {message}")
    if condition:
        checks_passed += 1
    else:
        issues.append(message)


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


def record_id(language: Any, query_id: Any, sentence_id: Any) -> str:
    identity = [norm(language).upper(), norm(query_id), int(float(norm(sentence_id)))]
    return hashlib.sha256(json.dumps(identity, ensure_ascii=False).encode("utf-8")).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def normalize_class(value: Any) -> str:
    text = str(value).strip().upper()
    if text in LABELS:
        return text
    try:
        number = int(text)
        return {0: "ANI", 1: "CON", 2: "NONE"}[number]
    except (ValueError, KeyError):
        raise ValueError(f"Unexpected classifier class {value!r}")


def main() -> int:
    print("=" * 96)
    print("FAJC OUTER-TEST ROUTING — INDEPENDENT AUDIT v1.2")
    print("No gold labels; no model/API calls; no performance metrics")
    print(f"Working directory: {ROOT.resolve()}")
    print("=" * 96)

    required_paths = [
        ROUTE_MANIFEST_PATH, ROUTE_PARQUET_DEFAULT,
        FEATURE_MANIFEST_PATH, FEATURE_AUDIT_PATH, FEATURE_PARQUET_DEFAULT,
        CANONICAL, QUERY_INDEX, SPLIT_ASSIGNMENTS, SPLIT_MANIFEST_PATH,
        DEV_CAL, DEV_FEATURE_MANIFEST_PATH, DEV_FEATURE_AUDIT_PATH, CAL_AUDIT_PATH,
    ]
    for path in required_paths:
        check(path.is_file(), f"Required file exists: {path}")
    if any(not p.is_file() for p in required_paths):
        print("\nAUDIT BLOCKED: required files are missing. No files were written.")
        return 1

    if ROUTE_AUDIT_JSON.exists() or ROUTE_AUDIT_MD.exists():
        print("\nAUDIT BLOCKED: an audit report already exists. Preserve it and choose a new report path if re-auditing.")
        return 1

    # Read all manifests and validate provenance.
    try:
        route_manifest = load_json(ROUTE_MANIFEST_PATH)
        feature_manifest = load_json(FEATURE_MANIFEST_PATH)
        feature_audit = load_json(FEATURE_AUDIT_PATH)
        split_manifest = load_json(SPLIT_MANIFEST_PATH)
        dev_feature_manifest = load_json(DEV_FEATURE_MANIFEST_PATH)
        dev_feature_audit = load_json(DEV_FEATURE_AUDIT_PATH)
        cal_audit = load_json(CAL_AUDIT_PATH)
    except Exception as exc:
        print(f"\nAUDIT BLOCKED: could not read provenance manifest: {exc}")
        return 1

    print("\n--- 1. Manifest and artifact hashes ---")
    check(route_manifest.get("experiment_id") == "EXP4_FAJC_OUTER_TEST_ROUTING_V1_2", "Correct routing experiment ID")
    check(route_manifest.get("mode") == "outer_test", "Routing artifact mode is outer_test")
    check(route_manifest.get("status") == "OUTER_TEST_ROUTING_GENERATED_PENDING_INDEPENDENT_AUDIT", "Routing manifest remains pending independent audit")
    check(route_manifest.get("routing_rule") == EXPECTED_ROUTING_RULE, "Routing manifest rule matches frozen contract")
    check(route_manifest.get("class_probability_order") == list(LABELS), "Manifest probability order is ANI/CON/NONE")
    check(route_manifest.get("frozen_thresholds") == {str(k): v for k, v in EXPECTED_THRESHOLDS.items()}, "Manifest frozen thresholds are exact")
    check(route_manifest.get("features_include_gold_labels") is False, "Routing manifest confirms feature table has no gold labels")
    check(route_manifest.get("gold_label_columns_loaded") is False, "Routing manifest confirms gold-label columns were not loaded")
    check(route_manifest.get("gold_labels_used_for_routing") is False, "Routing manifest confirms gold labels were not used for routing")
    check(route_manifest.get("outer_test_labels_or_predictions_used") is False, "Routing manifest confirms outer-test labels/predictions were not used")
    check(route_manifest.get("specialist_verifier_calls_made") is False, "Routing stage made no specialist verifier calls")
    check(route_manifest.get("performance_metrics_calculated") is False, "Routing stage calculated no performance metrics")

    check(feature_manifest.get("status") == "OUTER_TEST_FEATURES_AUDITED_PASS", "Outer-test NLI features have audited PASS status")
    check(feature_audit.get("status") == "PASS" and feature_audit.get("problems") == [], "Outer-test NLI independent audit passed with no problems")
    check(feature_audit.get("outer_test_labels_or_predictions_used_for_routing_or_tuning") is False, "Feature audit confirms no label/prediction use for routing/tuning")
    check(feature_manifest.get("model_id") == EXPECTED_FEATURE_MODEL_ID, "Feature manifest uses frozen NLI model")
    check(feature_manifest.get("model_revision") == EXPECTED_FEATURE_MODEL_REVISION, "Feature manifest uses pinned NLI revision")
    check(feature_manifest.get("features_include_gold_labels") is False, "Feature manifest excludes gold labels")
    check(feature_manifest.get("gold_labels_used_for_feature_extraction") is False, "Feature manifest confirms labels were not used for extraction")
    check(feature_manifest.get("feature_columns") == EXPECTED_FEATURES, "Feature manifest has exact frozen 15-feature order")
    check(split_manifest.get("status") == "PASS" and split_manifest.get("dataset") == "MEMERAG-EXT", "Split manifest is audited MEMERAG-EXT")
    check(split_manifest.get("seed") == 42 and split_manifest.get("n_folds") == 5, "Split manifest has frozen seed and five folds")
    check(dev_feature_manifest.get("feature_file_sha256") == EXPECTED_DEV_FEATURE_SHA256, "Frozen DEV/CAL NLI feature hash is correct")
    check(dev_feature_audit.get("status") == "PASS", "Frozen DEV/CAL NLI feature audit is PASS")
    check(cal_audit.get("status") == "PASS" and cal_audit.get("problems") == [], "Calibration-policy audit is PASS with no problems")
    check(cal_audit.get("outer_test_used_by_audit") is False, "Calibration-policy audit did not use outer-test data")
    check(cal_audit.get("source_artifact_sha256") == EXPECTED_DEV_CAL_SHA256, "Calibration-policy audit points to frozen DEV/CAL source")
    check(cal_audit.get("feature_table_sha256") == EXPECTED_DEV_FEATURE_SHA256, "Calibration-policy audit points to frozen DEV/CAL NLI feature table")

    route_file = ROUTE_DIR / str(route_manifest.get("output_file", ROUTE_PARQUET_DEFAULT.name))
    feature_file = FEATURE_DIR / str(feature_manifest.get("feature_file", FEATURE_PARQUET_DEFAULT.name))
    check(route_file.is_file(), f"Routing parquet exists: {route_file}")
    check(feature_file.is_file(), f"Feature parquet exists: {feature_file}")
    if not route_file.is_file() or not feature_file.is_file():
        print("\nAUDIT BLOCKED: parquet artifact missing. No reports written.")
        return 1

    route_hash = sha256_file(route_file)
    feature_hash = sha256_file(feature_file)
    check(route_hash == route_manifest.get("output_file_sha256"), "Routing parquet SHA-256 matches routing manifest")
    check(feature_hash == feature_manifest.get("feature_file_sha256"), "NLI feature parquet SHA-256 matches feature manifest")
    check(sha256_file(FEATURE_MANIFEST_PATH) == route_manifest.get("source_feature_manifest_sha256"), "Routing manifest points to exact NLI feature manifest bytes")
    check(sha256_file(FEATURE_AUDIT_PATH) == route_manifest.get("source_feature_audit_sha256"), "Routing manifest points to exact independent feature audit bytes")
    check(feature_hash == route_manifest.get("source_feature_sha256"), "Routing manifest points to exact audited feature parquet")
    check(sha256_file(SPLIT_ASSIGNMENTS) == route_manifest.get("split_assignments_sha256"), "Routing manifest split-assignment hash matches")
    check(sha256_file(SPLIT_MANIFEST_PATH) == route_manifest.get("split_manifest_sha256"), "Routing manifest split-manifest hash matches")
    check(route_manifest.get("development_source_sha256") == EXPECTED_DEV_CAL_SHA256, "Routing manifest records frozen DEV/CAL source hash")
    check(route_manifest.get("development_feature_sha256") == EXPECTED_DEV_FEATURE_SHA256, "Routing manifest records frozen DEV/CAL feature hash")

    # Load canonical only with identity columns; do not request label columns.
    print("\n--- 2. Source identities / fold assignment (no label columns) ---")
    try:
        canonical = pd.read_parquet(CANONICAL, columns=["language", "query_id", "sentence_id"])
        query_index = pd.read_parquet(QUERY_INDEX, columns=["language", "query_id", "query_key", "context_group_id"])
        assignments = pd.read_parquet(SPLIT_ASSIGNMENTS, columns=["language", "query_id", "query_key", "context_group_id", "outer_fold"])
        features = pd.read_parquet(feature_file)
        routes = pd.read_parquet(route_file)
    except Exception as exc:
        print(f"\nAUDIT BLOCKED: unable to load required parquet columns: {exc}")
        return 1

    check(not any("gold" in c.lower() or "label" in c.lower() or "factuality" in c.lower() for c in canonical.columns), "Canonical frame contains only non-label identity columns")
    check(len(canonical) == 1352, "Canonical source has 1,352 sentence rows")
    canonical_keys = [sentence_key(*row) for row in canonical[list(KEY_COLS)].itertuples(index=False, name=None)]
    check(len(set(canonical_keys)) == 1352, "Canonical sentence identities are unique")
    query_index["_qkey"] = [query_key(l, q) for l, q in zip(query_index["language"], query_index["query_id"])]
    assignments["_qkey"] = [query_key(l, q) for l, q in zip(assignments["language"], assignments["query_id"])]
    check(len(query_index) == 750 and query_index["_qkey"].nunique() == 750, "Query index contains 750 unique language/query identities")
    check(len(assignments) == 750 and assignments["_qkey"].nunique() == 750, "Split assignments contain 750 unique language/query identities")
    check(set(query_index["_qkey"]) == set(assignments["_qkey"]), "Query-index identities equal split-assignment identities")
    if set(query_index["_qkey"]) == set(assignments["_qkey"]):
        qi_by_key = {r["_qkey"]: r for _, r in query_index.iterrows()}
        ass_by_key = {r["_qkey"]: r for _, r in assignments.iterrows()}
        qmeta_ok = all(
            norm(qi_by_key[k]["query_key"]) == norm(ass_by_key[k]["query_key"])
            and norm(qi_by_key[k]["context_group_id"]) == norm(ass_by_key[k]["context_group_id"])
            for k in qi_by_key
        )
        check(qmeta_ok, "Query-key and context-group metadata agree between index and assignments")
    assignment_by_query = {
        query_key(r["language"], r["query_id"]): int(r["outer_fold"])
        for _, r in assignments.iterrows()
    }
    canonical_fold_keys = {
        sentence_key(l, q, s): assignment_by_query.get(query_key(l, q))
        for l, q, s in canonical[["language", "query_id", "sentence_id"]].itertuples(index=False, name=None)
    }
    check(all(v in EXPECTED_FOLD_ROWS for v in canonical_fold_keys.values()), "Every canonical sentence maps to one frozen outer fold")

    print("\n--- 3. Routing table identity, schema and decision checks ---")
    required_route_cols = {
        "outer_fold", "language", "query_id", "sentence_id", "query_key",
        "context_group_id", "nli_record_id", "p_ani", "p_con", "p_none",
        "max_special_probability", "frozen_threshold", "routing_decision",
        "route_reason", "policy_sha256", "router_sha256",
    }
    check(required_route_cols.issubset(routes.columns), f"Routing table has required columns (missing={sorted(required_route_cols - set(routes.columns))})")
    forbidden_cols = [c for c in routes.columns if any(term in c.lower() for term in ("gold", "factuality", "verdict", "router_target", "accuracy", "f1", "miss_rate"))]
    check(not forbidden_cols, f"Routing table has no gold-label or performance columns (found={forbidden_cols})")
    check(len(routes) == 1352, "Routing table contains 1,352 rows")
    if not required_route_cols.issubset(routes.columns):
        print("\nAUDIT BLOCKED: routing columns missing; no reports written.")
        return 1

    route_keys = [sentence_key(l, q, s) for l, q, s in routes[list(KEY_COLS)].itertuples(index=False, name=None)]
    check(len(set(route_keys)) == 1352, "Routing table has 1,352 unique sentence identities")
    check(set(route_keys) == set(canonical_keys), "Routing identities exactly match all canonical sentence identities")
    route_fold_ok = all(int(fold) == canonical_fold_keys.get(k) for fold, k in zip(routes["outer_fold"], route_keys))
    check(route_fold_ok, "Every routing row belongs to the canonical frozen outer fold")
    expected_counts = {int(k): int(v) for k, v in EXPECTED_FOLD_ROWS.items()}
    observed_fold_counts = {int(k): int(v) for k, v in routes["outer_fold"].value_counts().to_dict().items()}
    check(observed_fold_counts == expected_counts, f"Routing fold row counts match {expected_counts}")
    feature_by_key = {
        sentence_key(r.language, r.query_id, r.sentence_id): r
        for r in features.itertuples(index=False)
    }
    route_expected_ids = {k: str(r.nli_record_id) for k, r in feature_by_key.items()}
    route_id_map = {k: str(v) for k, v in zip(route_keys, routes["nli_record_id"])}
    check(route_id_map == route_expected_ids, "Routing NLI record IDs exactly match audited feature records")
    metadata_match = True
    for _, route_row in routes.iterrows():
        k = sentence_key(route_row["language"], route_row["query_id"], route_row["sentence_id"])
        frow = feature_by_key.get(k)
        if frow is None:
            metadata_match = False
            break
        if norm(route_row["query_key"]) != norm(frow.query_key):
            metadata_match = False
            break
        if norm(route_row["context_group_id"]) != norm(frow.context_group_id):
            metadata_match = False
            break
    check(metadata_match, "Routing query_key and context_group_id match the audited feature rows")

    # Check metadata and labels are absent in all routed rows, and probabilities are numeric/valid.
    probs = routes[["p_ani", "p_con", "p_none"]].to_numpy(dtype=float)
    finite_probs = np.isfinite(probs).all()
    check(finite_probs, "All routing probabilities are finite")
    probabilities_in_range = bool(((probs >= -1e-8) & (probs <= 1 + 1e-8)).all())
    check(probabilities_in_range, "All routing probabilities lie in [0,1]")
    sums_ok = bool(np.allclose(probs.sum(axis=1), 1.0, atol=1e-6))
    check(sums_ok, "Each ANI/CON/NONE probability row sums to one")
    max_special = np.maximum(routes["p_ani"].to_numpy(dtype=float), routes["p_con"].to_numpy(dtype=float))
    check(bool(np.allclose(max_special, routes["max_special_probability"].to_numpy(dtype=float), atol=1e-10)), "Stored maximum-special probability recomputes from ANI/CON probabilities")
    expected_threshold_series = routes["outer_fold"].astype(int).map(EXPECTED_THRESHOLDS).to_numpy(dtype=float)
    check(bool(np.allclose(expected_threshold_series, routes["frozen_threshold"].to_numpy(dtype=float), atol=0, rtol=0)), "Each row retains its frozen fold threshold")
    route_decisions_expected = np.full(len(routes), "NONE", dtype=object)
    special_indices = max_special >= expected_threshold_series
    # np.argmax chooses ANI on exact ties, matching the frozen rule.
    route_decisions_expected[special_indices] = np.where(
        routes.loc[special_indices, "p_ani"].to_numpy(dtype=float)
        >= routes.loc[special_indices, "p_con"].to_numpy(dtype=float),
        "ANI", "CON"
    )
    check(bool(np.array_equal(route_decisions_expected, routes["routing_decision"].astype(str).to_numpy())), "All saved routing decisions independently match frozen threshold/argmax rule")
    expected_reason = np.where(special_indices, "specialist_threshold_met", "below_threshold")
    check(bool(np.array_equal(expected_reason, routes["route_reason"].astype(str).to_numpy())), "Every route reason matches the frozen decision rule")
    check(set(routes["routing_decision"].astype(str).unique()).issubset(set(LABELS)), "Routing decisions contain only ANI, CON or NONE")

    # Every routed row must include hashes of the exact per-fold frozen policy/package.
    package_by_fold: dict[int, dict[str, Any]] = {}
    package_errors = []
    for fold, threshold in EXPECTED_THRESHOLDS.items():
        policy_path = POLICY_DIR / f"outer_fold_{fold}" / "frozen_routing_policy.json"
        router_path = POLICY_DIR / f"outer_fold_{fold}" / "nli_router.joblib"
        try:
            policy = load_json(policy_path)
            pkg = joblib.load(router_path)
            check(policy.get("outer_fold") == fold and pkg.get("outer_fold") == fold, f"Fold {fold} policy/router identity is correct")
            check(float(policy.get("threshold", -1)) == threshold and float(pkg.get("threshold", -1)) == threshold, f"Fold {fold} thresholds remain frozen at {threshold:.2f}")
            check(policy.get("routing_rule") == EXPECTED_ROUTING_RULE and pkg.get("routing_policy") == EXPECTED_ROUTING_RULE, f"Fold {fold} decision rule matches")
            check(policy.get("outer_test_used") is False and pkg.get("outer_test_used") is False, f"Fold {fold} training/policy metadata states outer-test was not used")
            check(list(pkg.get("feature_columns", [])) == EXPECTED_FEATURES, f"Fold {fold} package has frozen feature order")
            clf = pkg.get("classifier")
            classes = [normalize_class(v) for v in clf.classes_]
            check(set(classes) == set(LABELS) and len(classes) == 3, f"Fold {fold} classifier class names are ANI/CON/NONE")
            expected_hash_info = route_manifest.get("fold_packages", {}).get(str(fold), {})
            policy_sha = sha256_file(policy_path)
            router_sha = sha256_file(router_path)
            check(expected_hash_info.get("policy_sha256") == policy_sha, f"Fold {fold} policy hash matches routing manifest")
            check(expected_hash_info.get("router_sha256") == router_sha, f"Fold {fold} router package hash matches routing manifest")
            fold_rows = routes[routes["outer_fold"].astype(int).eq(fold)]
            check(set(fold_rows["policy_sha256"].astype(str)) == {policy_sha}, f"Fold {fold} routing rows cite the correct policy hash")
            check(set(fold_rows["router_sha256"].astype(str)) == {router_sha}, f"Fold {fold} routing rows cite the correct router hash")
            package_by_fold[fold] = {"classifier": clf, "classes": classes, "policy_sha256": policy_sha, "router_sha256": router_sha, "policy": policy, "router_package": pkg}
        except Exception as exc:
            package_errors.append(f"Fold {fold} package audit exception: {exc}")
            issues.append(package_errors[-1])
            print(f"  [FAIL] Fold {fold} package audit loads and verifies: {exc}")

    # Independent recomputation of probabilities from the stored classifier and frozen feature order.
    print("\n--- 4. Independent classifier probability recomputation ---")
    all_prob_match = len(package_by_fold) == 5
    for fold in range(5):
        if fold not in package_by_fold:
            all_prob_match = False
            continue
        route_subset = routes[routes["outer_fold"].astype(int).eq(fold)].copy()
        feat_subset = features[features["outer_fold"].astype(int).eq(fold)].copy()
        feat_by_key = {
            sentence_key(r.language, r.query_id, r.sentence_id): r
            for r in feat_subset.itertuples(index=False)
        }
        X = np.asarray([
            [float(getattr(feat_by_key[k], col)) for col in EXPECTED_FEATURES]
            for k in [sentence_key(l, q, s) for l, q, s in route_subset[list(KEY_COLS)].itertuples(index=False, name=None)]
        ], dtype=float)
        classifier = package_by_fold[fold]["classifier"]
        raw = classifier.predict_proba(X)
        class_order = package_by_fold[fold]["classes"]
        index = {name: i for i, name in enumerate(class_order)}
        recomputed = raw[:, [index["ANI"], index["CON"], index["NONE"]]]
        saved = route_subset[["p_ani", "p_con", "p_none"]].to_numpy(dtype=float)
        match = recomputed.shape == saved.shape and np.allclose(recomputed, saved, atol=1e-12, rtol=1e-10)
        check(bool(match), f"Fold {fold} saved probabilities independently recompute from frozen classifier")
        all_prob_match = all_prob_match and bool(match)
    check(all_prob_match, "All five folds' saved probabilities match frozen classifiers")

    print("\n--- 5. Counts and manifest consistency ---")
    observed_decision_counts = {}
    for fold in range(5):
        subset = routes[routes["outer_fold"].astype(int).eq(fold)]
        observed_decision_counts[str(fold)] = {str(k): int(v) for k, v in subset["routing_decision"].value_counts().to_dict().items()}
        print(f"  Fold {fold}: {len(subset)} rows; routes={observed_decision_counts[str(fold)]}")
    check(observed_decision_counts == route_manifest.get("routing_decision_counts_by_fold"), "Per-fold route counts match routing manifest")
    check({str(k): int(v) for k, v in observed_fold_counts.items()} == route_manifest.get("fold_row_counts"), "Per-fold row counts match routing manifest")
    total_routes = {str(k): int(v) for k, v in routes["routing_decision"].value_counts().to_dict().items()}
    print(f"  Overall route counts (routing distribution only, not performance): {total_routes}")

    ok = not issues
    report = {
        "experiment_id": "EXP4_FAJC_OUTER_TEST_ROUTING_V1_2_AUDIT",
        "status": "PASS" if ok else "FAIL",
        "audit_version": "1.2-independent-routing",
        "routing_directory": str(ROUTE_DIR.resolve()),
        "routing_manifest_sha256_before_audit": sha256_file(ROUTE_MANIFEST_PATH),
        "routing_parquet_sha256": route_hash,
        "source_feature_sha256": feature_hash,
        "source_feature_manifest_sha256": sha256_file(FEATURE_MANIFEST_PATH),
        "source_feature_audit_sha256": sha256_file(FEATURE_AUDIT_PATH),
        "n_routing_rows": int(len(routes)),
        "fold_row_counts": {str(k): int(v) for k, v in observed_fold_counts.items()},
        "route_counts_by_fold": observed_decision_counts,
        "route_counts_overall": total_routes,
        "frozen_thresholds": {str(k): float(v) for k, v in EXPECTED_THRESHOLDS.items()},
        "probabilities_independently_recomputed": all_prob_match,
        "probability_order": list(LABELS),
        "routing_rule_recomputed": True,
        "gold_label_columns_loaded": False,
        "gold_labels_used": False,
        "verifier_calls_made": False,
        "performance_metrics_calculated": False,
        "checks_passed": checks_passed,
        "problems": issues,
    }

    print("\n--- Audit summary ---")
    if ok:
        print(f"AUDIT PASS: {checks_passed} checks passed; no issues found.")
    else:
        print(f"AUDIT FAIL: {len(issues)} issue(s) found after {checks_passed} passing checks.")
        for problem in issues[:40]:
            print(" -", problem)

    # Write an audit report for traceability. Never mutate model or parquet bytes.
    try:
        ROUTE_AUDIT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
        md = [
            "# FAJC Outer-Test Routing Independent Audit v1.2",
            "",
            f"- Status: **{report['status']}**",
            f"- Routing rows: {len(routes)}",
            f"- Checks passed: {checks_passed}",
            f"- Problems: {len(issues)}",
            f"- Routing parquet SHA-256: `{route_hash}`",
            f"- Source feature SHA-256: `{feature_hash}`",
            f"- Frozen thresholds: `{EXPECTED_THRESHOLDS}`",
            f"- Independent probability recomputation: `{all_prob_match}`",
            "- Gold-label columns were not loaded.",
            "- No verifier calls or performance metrics were performed.",
            "",
        ]
        if issues:
            md += ["## Issues", ""] + [f"- {p}" for p in issues]
        ROUTE_AUDIT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
        if ok:
            route_manifest["status"] = "OUTER_TEST_ROUTING_AUDITED_PASS"
            route_manifest["independent_audit_status"] = "PASS"
            route_manifest["independent_audit_json"] = ROUTE_AUDIT_JSON.name
            route_manifest["independent_audit_json_sha256"] = sha256_file(ROUTE_AUDIT_JSON)
            route_manifest["independent_audit_markdown"] = ROUTE_AUDIT_MD.name
            route_manifest["independent_audit_probabilities_recomputed"] = True
            ROUTE_MANIFEST_PATH.write_text(json.dumps(route_manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
            print(f"Audit JSON: {ROUTE_AUDIT_JSON.resolve()}")
            print(f"Audit Markdown: {ROUTE_AUDIT_MD.resolve()}")
            print("Routing manifest updated to OUTER_TEST_ROUTING_AUDITED_PASS; routing parquet/model files unchanged.")
        else:
            print(f"Failure report JSON: {ROUTE_AUDIT_JSON.resolve()}")
            print("Routing manifest status was not changed because the audit did not pass.")
    except Exception as exc:
        print(f"Could not write audit report/update manifest: {exc}")
        return 1

    print("No model/API calls, no gold labels, no verifier calls, no performance metrics.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
