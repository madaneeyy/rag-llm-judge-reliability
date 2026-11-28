#!/usr/bin/env python
"""Independent integrity audit for FAJC v1.2 NLI calibration-selected router packages."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score

DEFAULT_POLICY_DIR = Path("experiments/runs/fajc_rag/router_v1_2_nli_calibration_policy")
DEFAULT_FEATURE_DIR = Path("experiments/runs/fajc_rag/router_v1_2_nli")
SOURCE_ARTIFACT = Path("experiments/runs/fajc_rag/development/fajc_development_calibration.parquet")
TRAINING_MANIFEST = Path("experiments/runs/fajc_rag/routers_v1_candidate_preserving/fajc_router_training_manifest.json")
EXPECTED_SOURCE_SHA256 = "a9269f7d7071dd3ee3b3d7e919d29d7ff8df6e18f8db435629ce8c64f9714511"
KEY_COLS = ["language", "query_id", "sentence_id"]
LABELS = ["ANI", "CON", "NONE"]
LABEL_TO_ID = {"ANI": 0, "CON": 1, "NONE": 2}
ID_TO_LABEL = np.array(LABELS)
NLI_FEATURE_COLS = [
    f"nli_{cls}_{stat}"
    for cls in ["entailment", "neutral", "contradiction"]
    for stat in ["max", "mean", "top2_mean", "min", "std"]
]
EXPECTED_OBJECTIVE = [
    "maximize 3-class balanced accuracy",
    "maximize 3-class macro-F1",
    "minimize special-route rate",
    "maximize threshold",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_dump(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def ordered_proba(model: Any, X: Any) -> np.ndarray:
    raw = model.predict_proba(X)
    classes = [int(c) for c in model.classes_]
    if set(classes) != {0, 1, 2}:
        raise ValueError(f"Unexpected classes {classes}")
    columns = {c: i for i, c in enumerate(classes)}
    return raw[:, [columns[0], columns[1], columns[2]]]


def route_with_threshold(p: np.ndarray, threshold: float) -> np.ndarray:
    special = p[:, :2]
    max_special = special.max(axis=1)
    pred = np.full(len(p), LABEL_TO_ID["NONE"], dtype=np.int64)
    mask = max_special >= float(threshold)
    pred[mask] = special[mask].argmax(axis=1)
    return pred


def candidate_table(p: np.ndarray, y: np.ndarray, grid: list[float]) -> pd.DataFrame:
    rows = []
    for t in grid:
        pred = route_with_threshold(p, t)
        rows.append({
            "threshold": float(t),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0)),
            "special_route_rate": float(np.mean(pred != LABEL_TO_ID["NONE"])),
        })
    return pd.DataFrame(rows).sort_values(
        ["balanced_accuracy", "macro_f1", "special_route_rate", "threshold"],
        ascending=[False, False, True, False], kind="mergesort"
    ).reset_index(drop=True)


def make_model(cfg: dict[str, Any]) -> LogisticRegression:
    return LogisticRegression(
        C=float(cfg["C"]), solver=str(cfg["solver"]), max_iter=int(cfg["max_iter"]),
        class_weight=cfg["class_weight"], random_state=int(cfg["random_state"]),
    )


def audit(args: argparse.Namespace) -> dict[str, Any]:
    policy_dir = Path(args.policy_dir)
    feature_dir = Path(args.feature_dir)
    source_path = Path(args.input_artifact)
    training_manifest_path = Path(args.training_manifest)
    manifest_path = policy_dir / "nli_router_calibration_manifest.json"
    problems: list[str] = []
    checks: dict[str, Any] = {}

    required = [
        manifest_path,
        feature_dir / "nli_feature_manifest.json",
        feature_dir / "nli_features_independent_audit.json",
        feature_dir / "nli_features.parquet",
        source_path,
        training_manifest_path,
    ]
    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    feature_manifest_path = feature_dir / "nli_feature_manifest.json"
    feature_audit_path = feature_dir / "nli_features_independent_audit.json"
    feature_path = feature_dir / "nli_features.parquet"
    fm = json.loads(feature_manifest_path.read_text(encoding="utf-8"))
    fa = json.loads(feature_audit_path.read_text(encoding="utf-8"))
    tm = json.loads(training_manifest_path.read_text(encoding="utf-8"))

    def check(name: str, ok: bool, detail: Any = None) -> None:
        checks[name] = {"pass": bool(ok), "detail": detail}
        if not ok:
            problems.append(name)

    source_hash = sha256_file(source_path)
    check("source_artifact_hash_matches_frozen_input", source_hash == EXPECTED_SOURCE_SHA256 and source_hash == manifest.get("source_artifact_sha256"), source_hash)
    check("feature_manifest_is_audited_pass", fm.get("run_mode") == "full" and fm.get("status") == "FEATURES_AUDITED_PASS")
    check("feature_audit_pass", fa.get("run_mode") == "full" and fa.get("status") == "PASS")
    check("feature_audit_hash_matches_manifest", fm.get("independent_audit_json_sha256") == sha256_file(feature_audit_path))
    check("feature_table_hash_matches_manifest", fm.get("feature_file_sha256") == sha256_file(feature_path) == manifest.get("feature_table_sha256"))
    check("feature_manifest_hash_matches_calibration_manifest", sha256_file(feature_manifest_path) == manifest.get("feature_manifest_sha256"))
    check("feature_audit_hash_matches_calibration_manifest", sha256_file(feature_audit_path) == manifest.get("feature_audit_sha256"))
    check("training_manifest_hash_matches", sha256_file(training_manifest_path) == manifest.get("training_manifest_sha256"))
    check("frozen_threshold_objective_preserved", tm.get("threshold_selection", {}).get("objective") == EXPECTED_OBJECTIVE and manifest.get("threshold_selection", {}).get("objective") == EXPECTED_OBJECTIVE)
    grid = [float(x) for x in tm.get("threshold_selection", {}).get("candidate_grid", [])]
    expected_grid = [round(x, 2) for x in np.arange(0.34, 0.951, 0.01)]
    check("frozen_threshold_grid_preserved", len(grid) == len(expected_grid) and np.allclose(grid, expected_grid, atol=1e-8, rtol=0.0))
    check("outer_test_embargo_declared", manifest.get("outer_test_artifact_loaded") is False and manifest.get("outer_test_labels_or_predictions_used") is False)

    source = pd.read_parquet(source_path)
    features = pd.read_parquet(feature_path)
    check("source_has_dev_cal_only", set(source["fajc_partition"].astype(str).unique()).issubset({"development", "calibration"}))
    check("feature_rows_unique", not features[KEY_COLS].duplicated().any(), int(len(features)))
    check("feature_table_has_no_gold_target_columns", not any("gold_" in c.lower() or c.lower() == "router_target" for c in features.columns))
    check("feature_table_row_count", len(features) == 1352, int(len(features)))

    # Verify the two root-level aggregate tables against their recorded hashes.
    for filename, expected_hash in manifest.get("files", {}).items():
        path = policy_dir / filename
        check(f"root_{filename}_exists", path.exists())
        if path.exists():
            check(f"root_{filename}_hash_matches", sha256_file(path) == expected_hash)

    fold_summaries = []
    collected_predictions: list[pd.DataFrame] = []
    collected_candidates: list[pd.DataFrame] = []
    max_probability_diff = 0.0
    max_coef_diff = 0.0
    max_intercept_diff = 0.0
    for fold in range(5):
        fold_dir = policy_dir / f"outer_fold_{fold}"
        fold_manifest = manifest.get("outer_fold_summaries", [])
        summary_entry = next((x for x in fold_manifest if int(x.get("outer_fold", -1)) == fold), None)
        if summary_entry is None:
            problems.append(f"fold_{fold}_manifest_summary_missing")
            continue
        expected_files = summary_entry.get("artifacts", {})
        for filename, expected_hash in expected_files.items():
            path = fold_dir / filename
            check(f"fold_{fold}_{filename}_exists", path.exists())
            if path.exists():
                check(f"fold_{fold}_{filename}_hash_matches", sha256_file(path) == expected_hash)

        package_path = fold_dir / "nli_router.joblib"
        pred_path = fold_dir / "nli_calibration_predictions.parquet"
        threshold_path = fold_dir / "nli_threshold_candidates.csv"
        policy_path = fold_dir / "frozen_routing_policy.json"
        summary_path = fold_dir / "fold_summary.json"
        if not all(p.exists() for p in (package_path, pred_path, threshold_path, policy_path, summary_path)):
            problems.append(f"fold_{fold}_required_artifacts_missing")
            continue

        package = joblib.load(package_path)
        preds = pd.read_parquet(pred_path)
        saved_candidates = pd.read_csv(threshold_path)
        collected_predictions.append(preds.assign(outer_fold=fold))
        collected_candidates.append(saved_candidates.assign(outer_fold=fold))
        policy = json.loads(policy_path.read_text(encoding="utf-8"))
        fold_summary = json.loads(summary_path.read_text(encoding="utf-8"))

        fold_source = source.loc[source["outer_evaluation_fold"].eq(fold)]
        dev = fold_source.loc[fold_source["fajc_partition"].eq("development")].reset_index(drop=True)
        cal = fold_source.loc[fold_source["fajc_partition"].eq("calibration")].reset_index(drop=True)
        check(f"fold_{fold}_dev_cal_query_disjoint", not (set(dev["query_id"].astype(str)) & set(cal["query_id"].astype(str))) )
        check(f"fold_{fold}_development_count_matches", len(dev) == fold_summary.get("development_rows"))
        check(f"fold_{fold}_calibration_count_matches", len(cal) == fold_summary.get("calibration_rows"))
        check(f"fold_{fold}_calibration_prediction_rows_match", len(preds) == len(cal))
        if len(preds) != len(cal):
            continue
        saved_keys = preds[KEY_COLS].astype(str).to_numpy()
        source_keys = cal[KEY_COLS].astype(str).to_numpy()
        check(f"fold_{fold}_calibration_identity_order_matches", np.array_equal(saved_keys, source_keys))
        check(f"fold_{fold}_saved_targets_match_source", np.array_equal(preds["true_target"].astype(str).to_numpy(), cal["router_target"].astype(str).to_numpy()))

        dev_joined = dev.merge(features, on=KEY_COLS, how="left", validate="many_to_one", suffixes=("", "_feature"))
        cal_joined = cal.merge(features, on=KEY_COLS, how="left", validate="many_to_one", suffixes=("", "_feature"))
        check(f"fold_{fold}_feature_join_complete", len(dev_joined) == len(dev) and len(cal_joined) == len(cal) and not dev_joined[NLI_FEATURE_COLS].isna().any().any() and not cal_joined[NLI_FEATURE_COLS].isna().any().any())
        X_dev = dev_joined[NLI_FEATURE_COLS].to_numpy(dtype=float)
        X_cal = cal_joined[NLI_FEATURE_COLS].to_numpy(dtype=float)
        y_dev = np.asarray([LABEL_TO_ID[x] for x in dev["router_target"].astype(str)], dtype=np.int64)
        y_cal = np.asarray([LABEL_TO_ID[x] for x in cal["router_target"].astype(str)], dtype=np.int64)
        cfg = tm["classifier"]
        refit = make_model(cfg)
        refit.fit(X_dev, y_dev)
        saved_model = package.get("classifier")
        check(f"fold_{fold}_package_is_expected_experiment", package.get("experiment_id") == "EXP3_FAJC_NLI_ROUTER_V1_2" and int(package.get("outer_fold", -1)) == fold)
        check(f"fold_{fold}_package_source_hashes_match", package.get("source_artifact_sha256") == source_hash and package.get("feature_table_sha256") == sha256_file(feature_path))
        check(f"fold_{fold}_package_feature_columns_match", package.get("feature_columns") == NLI_FEATURE_COLS)
        check(f"fold_{fold}_package_outer_test_embargo", package.get("outer_test_used") is False)
        check(f"fold_{fold}_classifier_classes_match", saved_model is not None and set(int(x) for x in saved_model.classes_) == {0, 1, 2})
        if saved_model is not None and hasattr(saved_model, "coef_"):
            coef_diff = float(np.max(np.abs(np.asarray(saved_model.coef_) - np.asarray(refit.coef_))))
            intercept_diff = float(np.max(np.abs(np.asarray(saved_model.intercept_) - np.asarray(refit.intercept_))))
            max_coef_diff = max(max_coef_diff, coef_diff)
            max_intercept_diff = max(max_intercept_diff, intercept_diff)
            check(f"fold_{fold}_classifier_refits_from_development_only", coef_diff <= 1e-7 and intercept_diff <= 1e-7, {"max_coef_abs_diff": coef_diff, "max_intercept_abs_diff": intercept_diff})
            p_refit = ordered_proba(refit, X_cal)
            p_saved_model = ordered_proba(saved_model, X_cal)
            prob_diff = float(np.max(np.abs(p_refit - p_saved_model)))
            max_probability_diff = max(max_probability_diff, prob_diff)
            check(f"fold_{fold}_saved_model_probabilities_match_dev_refit", prob_diff <= 1e-7, prob_diff)
        else:
            continue

        p_stored = preds[["p_ANI", "p_CON", "p_NONE"]].to_numpy(dtype=float)
        p_diff = float(np.max(np.abs(p_stored - p_refit)))
        check(f"fold_{fold}_saved_calibration_probabilities_match", p_diff <= 1e-7, p_diff)
        t_candidates = candidate_table(p_refit, y_cal, grid)
        if list(saved_candidates.columns) != list(t_candidates.columns) or len(saved_candidates) != len(t_candidates):
            check(f"fold_{fold}_threshold_candidate_table_matches", False, "schema/count mismatch")
        else:
            numeric_cols = ["threshold", "balanced_accuracy", "macro_f1", "special_route_rate"]
            diff = float(np.max(np.abs(saved_candidates[numeric_cols].to_numpy(dtype=float) - t_candidates[numeric_cols].to_numpy(dtype=float))))
            check(f"fold_{fold}_threshold_candidate_table_matches", diff <= 1e-9, diff)

        chosen = float(t_candidates.iloc[0]["threshold"])
        package_t = float(package.get("threshold", np.nan))
        policy_t = float(policy.get("threshold", np.nan))
        summary_t = float(fold_summary.get("selected_threshold", np.nan))
        check(f"fold_{fold}_selected_threshold_recomputed", abs(package_t-chosen) <= 1e-9 and abs(policy_t-chosen) <= 1e-9 and abs(summary_t-chosen) <= 1e-9, {"recomputed": chosen, "package": package_t, "policy": policy_t, "summary": summary_t})
        check(f"fold_{fold}_routing_rule_matches", policy.get("routing_rule") == package.get("routing_policy"))
        expected_pred = route_with_threshold(p_refit, chosen)
        saved_pred = np.asarray([LABEL_TO_ID[x] for x in preds["route_prediction"].astype(str)], dtype=np.int64)
        check(f"fold_{fold}_route_predictions_match", np.array_equal(expected_pred, saved_pred))
        check(f"fold_{fold}_prediction_thresholds_match", np.allclose(preds["threshold"].to_numpy(dtype=float), chosen, atol=1e-9))
        check(f"fold_{fold}_policy_uses_calibration_for_threshold_only", policy.get("threshold_selected_on") == "this outer fold's calibration partition only" and policy.get("classifier_fit_on") == "this outer fold's development partition only")
        check(f"fold_{fold}_policy_grid_objective_match", policy.get("threshold_grid") == grid and policy.get("threshold_selection_objective") == EXPECTED_OBJECTIVE)
        check(f"fold_{fold}_fold_summary_labels_metrics_marked_as_selection", fold_summary.get("calibration_metrics_are_selection_metrics_not_unbiased_test_estimates") is True)

        fold_summaries.append({
            "outer_fold": fold,
            "development_rows": len(dev),
            "calibration_rows": len(cal),
            "selected_threshold": chosen,
            "calibration_selection_balanced_accuracy": float(t_candidates.iloc[0]["balanced_accuracy"]),
            "calibration_selection_macro_f1": float(t_candidates.iloc[0]["macro_f1"]),
            "calibration_selection_special_route_rate": float(t_candidates.iloc[0]["special_route_rate"]),
        })

    # Recompute the root-level concatenations to detect omissions, duplication,
    # reordering, or inconsistency with the individually audited fold files.
    aggregate_pred_path = policy_dir / "nli_calibration_predictions_all_folds.parquet"
    aggregate_candidate_path = policy_dir / "nli_threshold_candidates_all_folds.csv"
    if aggregate_pred_path.exists() and collected_predictions:
        aggregate_pred = pd.read_parquet(aggregate_pred_path)
        expected_pred = pd.concat(collected_predictions, ignore_index=True)
        pred_cols = ["outer_fold", *KEY_COLS, "true_target", "p_ANI", "p_CON", "p_NONE",
                     "max_special_probability", "argmax_special_class", "route_prediction", "threshold"]
        check("aggregate_calibration_prediction_row_count", len(aggregate_pred) == len(expected_pred) == 1842,
              {"observed": len(aggregate_pred), "expected": len(expected_pred)})
        if all(c in aggregate_pred.columns for c in pred_cols) and all(c in expected_pred.columns for c in pred_cols):
            a = aggregate_pred[pred_cols].reset_index(drop=True)
            e = expected_pred[pred_cols].reset_index(drop=True)
            identity_cols = ["outer_fold", *KEY_COLS, "true_target", "argmax_special_class", "route_prediction"]
            check("aggregate_calibration_prediction_identity_order_matches",
                  a[identity_cols].astype(str).equals(e[identity_cols].astype(str)))
            numeric_cols = ["p_ANI", "p_CON", "p_NONE", "max_special_probability", "threshold"]
            diff = float(np.max(np.abs(a[numeric_cols].to_numpy(dtype=float) - e[numeric_cols].to_numpy(dtype=float)))) if len(a) else 0.0
            check("aggregate_calibration_prediction_values_match", diff <= 1e-9, diff)
        else:
            check("aggregate_calibration_prediction_schema_matches", False,
                  {"observed_columns": list(aggregate_pred.columns), "expected_columns": list(expected_pred.columns)})
    else:
        check("aggregate_calibration_prediction_artifact_exists", False)

    if aggregate_candidate_path.exists() and collected_candidates:
        aggregate_cand = pd.read_csv(aggregate_candidate_path)
        expected_cand = pd.concat(collected_candidates, ignore_index=True)
        cand_cols = ["outer_fold", "threshold", "balanced_accuracy", "macro_f1", "special_route_rate"]
        if all(c in aggregate_cand.columns for c in cand_cols) and all(c in expected_cand.columns for c in cand_cols):
            a = aggregate_cand[cand_cols].reset_index(drop=True)
            e = expected_cand[cand_cols].reset_index(drop=True)
            check("aggregate_threshold_candidate_row_count", len(a) == len(e) == 5 * len(grid),
                  {"observed": len(a), "expected": len(e)})
            identity_equal = np.array_equal(a["outer_fold"].to_numpy(dtype=int), e["outer_fold"].to_numpy(dtype=int))
            numeric_diff = float(np.max(np.abs(a[cand_cols[1:]].to_numpy(dtype=float) - e[cand_cols[1:]].to_numpy(dtype=float)))) if len(a) else 0.0
            check("aggregate_threshold_candidate_table_matches", identity_equal and numeric_diff <= 1e-9,
                  {"numeric_max_abs_diff": numeric_diff, "fold_order_matches": identity_equal})
        else:
            check("aggregate_threshold_candidate_schema_matches", False,
                  {"observed_columns": list(aggregate_cand.columns), "expected_columns": list(expected_cand.columns)})
    else:
        check("aggregate_threshold_candidate_artifact_exists", False)

    problems = sorted(set(problems))
    result = {
        "experiment_id": "EXP3_FAJC_NLI_ROUTER_V1_2",
        "status": "PASS" if not problems else "FAIL",
        "policy_directory": str(policy_dir.resolve()),
        "source_artifact_sha256": source_hash,
        "feature_table_sha256": sha256_file(feature_path),
        "folds_audited": len(fold_summaries),
        "max_abs_classifier_coefficient_difference_vs_development_refit": max_coef_diff,
        "max_abs_classifier_intercept_difference_vs_development_refit": max_intercept_diff,
        "max_abs_probability_difference_vs_development_refit": max_probability_diff,
        "outer_test_used_by_audit": False,
        "calibration_used_only_for_threshold_selection": True,
        "calibration_metrics_are_unbiased_final_estimates": False,
        "fold_summaries": fold_summaries,
        "checks": checks,
        "problems": problems,
    }
    report_path = policy_dir / "nli_router_calibration_independent_audit.json"
    json_dump(report_path, result)
    md_lines = [
        "# FAJC v1.2 NLI calibration-policy independent audit",
        "",
        f"**Status:** {result['status']}",
        f"**Folds audited:** {result['folds_audited']}/5",
        "**Outer-test data used by audit:** no",
        "**Calibration role:** threshold selection only; calibration selection metrics are not final performance estimates.",
        "",
        "## Fold thresholds and calibration selection metrics",
        "",
        "| Fold | Threshold | Selection balanced accuracy | Selection macro-F1 | Special-route rate |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in fold_summaries:
        md_lines.append(f"| {row['outer_fold']} | {row['selected_threshold']:.2f} | {row['calibration_selection_balanced_accuracy']:.4f} | {row['calibration_selection_macro_f1']:.4f} | {row['calibration_selection_special_route_rate']:.4f} |")
    md_lines += ["", "## Failed checks", ""]
    md_lines += [f"- {x}" for x in problems] if problems else ["None."]
    (policy_dir / "nli_router_calibration_independent_audit.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    if not problems:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["status"] = "CALIBRATION_POLICY_AUDITED_PASS"
        manifest["independent_audit_status"] = "PASS"
        manifest["independent_audit_json_sha256"] = sha256_file(report_path)
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    else:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["status"] = "CALIBRATION_POLICY_AUDIT_FAILED"
        manifest["independent_audit_status"] = "FAIL"
        manifest["independent_audit_json_sha256"] = sha256_file(report_path)
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")

    print(json.dumps(result, indent=2, ensure_ascii=False))
    if problems:
        raise SystemExit(2)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-dir", default=str(DEFAULT_POLICY_DIR))
    parser.add_argument("--feature-dir", default=str(DEFAULT_FEATURE_DIR))
    parser.add_argument("--input-artifact", default=str(SOURCE_ARTIFACT))
    parser.add_argument("--training-manifest", default=str(TRAINING_MANIFEST))
    args = parser.parse_args()
    audit(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
