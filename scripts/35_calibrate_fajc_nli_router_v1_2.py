#!/usr/bin/env python
"""Fit per-fold FAJC v1.2 NLI routers on development; select route thresholds on calibration only.

This stage does not load outer-test data or labels. It preserves v1.1's fixed
threshold grid, route function, and lexicographic objective exactly. Calibration
metrics are threshold-selection metrics, not unbiased final performance estimates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score

SOURCE_ARTIFACT = Path("experiments/runs/fajc_rag/development/fajc_development_calibration.parquet")
TRAINING_MANIFEST = Path("experiments/runs/fajc_rag/routers_v1_candidate_preserving/fajc_router_training_manifest.json")
FEATURE_ROOT = Path("experiments/runs/fajc_rag/router_v1_2_nli")
DEFAULT_OUTPUT = Path("experiments/runs/fajc_rag/router_v1_2_nli_calibration_policy")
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
        raise ValueError(f"Unexpected classifier classes: {classes}")
    col = {label_id: index for index, label_id in enumerate(classes)}
    p = raw[:, [col[0], col[1], col[2]]]
    if not np.isfinite(p).all() or not np.allclose(p.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("Invalid router class probabilities")
    return p


def route_with_threshold(probabilities: np.ndarray, threshold: float) -> np.ndarray:
    if probabilities.ndim != 2 or probabilities.shape[1] != 3:
        raise ValueError("Expected probability matrix with ANI, CON, NONE columns")
    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite probabilities supplied to routing policy")
    special = probabilities[:, :2]
    max_special = special.max(axis=1)
    special_class = special.argmax(axis=1)  # 0 ANI, 1 CON
    pred = np.full(len(probabilities), LABEL_TO_ID["NONE"], dtype=np.int64)
    use_special = max_special >= float(threshold)
    pred[use_special] = special_class[use_special]
    return pred


def evaluate_thresholds(probabilities: np.ndarray, y_true: np.ndarray, grid: list[float]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for threshold in grid:
        predicted = route_with_threshold(probabilities, threshold)
        rows.append({
            "threshold": float(threshold),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, predicted)),
            "macro_f1": float(f1_score(y_true, predicted, labels=[0, 1, 2], average="macro", zero_division=0)),
            "special_route_rate": float(np.mean(predicted != LABEL_TO_ID["NONE"])),
        })
    result = pd.DataFrame(rows).sort_values(
        ["balanced_accuracy", "macro_f1", "special_route_rate", "threshold"],
        ascending=[False, False, True, False], kind="mergesort"
    ).reset_index(drop=True)
    if result.empty:
        raise ValueError("Threshold grid produced no candidates")
    return result


def make_model(cfg: dict[str, Any]) -> LogisticRegression:
    if cfg.get("type", "LogisticRegression") != "LogisticRegression":
        raise ValueError(f"Unsupported frozen classifier type: {cfg.get('type')}")
    return LogisticRegression(
        C=float(cfg["C"]),
        solver=str(cfg["solver"]),
        max_iter=int(cfg["max_iter"]),
        class_weight=cfg["class_weight"],
        random_state=int(cfg["random_state"]),
    )


def validate_inputs(feature_dir: Path, source_path: Path, training_manifest_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, Any], dict[str, Any]]:
    feature_manifest_path = feature_dir / "nli_feature_manifest.json"
    audit_path = feature_dir / "nli_features_independent_audit.json"
    feature_path = feature_dir / "nli_features.parquet"
    for path in (feature_manifest_path, audit_path, feature_path, source_path, training_manifest_path):
        if not path.exists():
            raise FileNotFoundError(path)

    fm = json.loads(feature_manifest_path.read_text(encoding="utf-8"))
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    tm = json.loads(training_manifest_path.read_text(encoding="utf-8"))

    source_hash = sha256_file(source_path)
    if source_hash != EXPECTED_SOURCE_SHA256:
        raise ValueError("Frozen development/calibration source SHA-256 mismatch")
    if fm.get("run_mode") != "full" or fm.get("status") != "FEATURES_AUDITED_PASS":
        raise ValueError("Only full NLI features with an independent PASS audit are eligible")
    if audit.get("status") != "PASS" or audit.get("run_mode") != "full":
        raise ValueError("Independent full feature audit is not PASS")
    if fm.get("independent_audit_json_sha256") != sha256_file(audit_path):
        raise ValueError("NLI feature manifest does not hash the current audit report")
    if fm.get("input_artifact_sha256") != source_hash:
        raise ValueError("NLI features were extracted from a different source artifact")
    if fm.get("feature_file_sha256") != sha256_file(feature_path):
        raise ValueError("NLI feature table SHA-256 differs from its manifest")
    if fm.get("outer_test_artifact_loaded") is not False or fm.get("outer_test_labels_or_predictions_used") is not False:
        raise ValueError("NLI feature manifest does not preserve the outer-test embargo")
    threshold_cfg = tm.get("threshold_selection", {})
    if threshold_cfg.get("calibration_only") is not True:
        raise ValueError("Frozen training manifest does not declare calibration-only threshold selection")
    if threshold_cfg.get("objective") != EXPECTED_OBJECTIVE:
        raise ValueError("Threshold objective differs from the frozen v1.1 objective")
    grid = [float(x) for x in threshold_cfg.get("candidate_grid", [])]
    expected_grid = [round(x, 2) for x in np.arange(0.34, 0.951, 0.01)]
    if len(grid) != len(expected_grid) or not np.allclose(grid, expected_grid, atol=1e-8, rtol=0.0):
        raise ValueError("Threshold grid differs from the pre-registered v1.1 grid")

    source = pd.read_parquet(source_path)
    features = pd.read_parquet(feature_path)
    if set(source["fajc_partition"].astype(str).unique()) - {"development", "calibration"}:
        raise ValueError("Unexpected partition in frozen source artifact")
    if set(NLI_FEATURE_COLS) - set(features.columns):
        raise ValueError(f"Missing NLI feature columns: {sorted(set(NLI_FEATURE_COLS) - set(features.columns))}")
    if set(KEY_COLS) - set(features.columns):
        raise ValueError(f"Missing feature join key(s): {sorted(set(KEY_COLS) - set(features.columns))}")
    if features[KEY_COLS].duplicated().any():
        raise ValueError("NLI feature identities are not unique")
    forbidden = [c for c in features.columns if "gold_" in c.lower() or c.lower() == "router_target"]
    if forbidden:
        raise ValueError(f"Gold labels leaked into NLI feature table: {forbidden}")
    if len(features) != 1352:
        raise ValueError(f"Expected 1352 unique NLI feature records; got {len(features)}")
    if not np.isfinite(features[NLI_FEATURE_COLS].to_numpy(dtype=float)).all():
        raise ValueError("NLI feature table contains non-finite feature values")
    return source, features, fm, audit, tm


def run(args: argparse.Namespace) -> dict[str, Any]:
    feature_dir = Path(args.feature_dir)
    source_path = Path(args.input_artifact)
    training_manifest_path = Path(args.training_manifest)
    outdir = Path(args.output_dir)
    if outdir.exists() and any(outdir.iterdir()):
        raise FileExistsError(f"Output directory already exists and is non-empty: {outdir.resolve()}. Preserve it and choose a new --output-dir.")

    source, features, fm, audit, tm = validate_inputs(feature_dir, source_path, training_manifest_path)
    classifier_cfg = tm["classifier"]
    grid = [float(x) for x in tm["threshold_selection"]["candidate_grid"]]
    feature_path = feature_dir / "nli_features.parquet"
    feature_manifest_path = feature_dir / "nli_feature_manifest.json"
    audit_path = feature_dir / "nli_features_independent_audit.json"

    outdir.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix=f".{outdir.name}.tmp-", dir=str(outdir.parent)))
    fold_summaries: list[dict[str, Any]] = []
    all_predictions: list[pd.DataFrame] = []
    try:
        for fold in range(5):
            fold_dir = temp_dir / f"outer_fold_{fold}"
            fold_dir.mkdir(parents=True, exist_ok=True)
            fold_source = source.loc[source["outer_evaluation_fold"].eq(fold)]
            dev = fold_source.loc[fold_source["fajc_partition"].eq("development")].reset_index(drop=True)
            cal = fold_source.loc[fold_source["fajc_partition"].eq("calibration")].reset_index(drop=True)
            if dev.empty or cal.empty:
                raise ValueError(f"Fold {fold}: development or calibration partition is empty")
            if set(dev["query_id"].astype(str)) & set(cal["query_id"].astype(str)):
                raise ValueError(f"Fold {fold}: query overlap between development and calibration")
            if set(dev["router_target"].astype(str)) != set(LABELS):
                raise ValueError(f"Fold {fold}: development partition must contain ANI, CON, NONE")
            if set(cal["router_target"].astype(str)) != set(LABELS):
                raise ValueError(f"Fold {fold}: calibration partition must contain ANI, CON, NONE")

            dev_joined = dev.merge(features, on=KEY_COLS, how="left", validate="many_to_one", suffixes=("", "_feature"))
            cal_joined = cal.merge(features, on=KEY_COLS, how="left", validate="many_to_one", suffixes=("", "_feature"))
            if len(dev_joined) != len(dev) or len(cal_joined) != len(cal):
                raise ValueError(f"Fold {fold}: feature join changed row counts")
            if dev_joined[NLI_FEATURE_COLS].isna().any().any() or cal_joined[NLI_FEATURE_COLS].isna().any().any():
                raise ValueError(f"Fold {fold}: NLI feature join has missing features")

            X_dev = dev_joined[NLI_FEATURE_COLS].to_numpy(dtype=float)
            y_dev_text = dev["router_target"].astype(str).to_numpy()
            y_dev = np.asarray([LABEL_TO_ID[x] for x in y_dev_text], dtype=np.int64)
            X_cal = cal_joined[NLI_FEATURE_COLS].to_numpy(dtype=float)
            y_cal_text = cal["router_target"].astype(str).to_numpy()
            y_cal = np.asarray([LABEL_TO_ID[x] for x in y_cal_text], dtype=np.int64)

            model = make_model(classifier_cfg)
            model.fit(X_dev, y_dev)
            p_cal = ordered_proba(model, X_cal)
            candidate_table = evaluate_thresholds(p_cal, y_cal, grid)
            selected = candidate_table.iloc[0]
            threshold = float(selected["threshold"])
            routed = route_with_threshold(p_cal, threshold)
            max_special = p_cal[:, :2].max(axis=1)
            special_class = p_cal[:, :2].argmax(axis=1)
            pred_frame = pd.DataFrame({
                "language": cal["language"].astype(str).to_numpy(),
                "query_id": cal["query_id"].astype(str).to_numpy(),
                "sentence_id": cal["sentence_id"].astype(int).to_numpy(),
                "query_key": cal["query_key"].astype(str).to_numpy(),
                "true_target": y_cal_text,
                "p_ANI": p_cal[:, 0],
                "p_CON": p_cal[:, 1],
                "p_NONE": p_cal[:, 2],
                "max_special_probability": max_special,
                "argmax_special_class": ID_TO_LABEL[special_class],
                "route_prediction": ID_TO_LABEL[routed],
                "threshold": threshold,
            })
            candidate_path = fold_dir / "nli_threshold_candidates.csv"
            pred_path = fold_dir / "nli_calibration_predictions.parquet"
            package_path = fold_dir / "nli_router.joblib"
            policy_path = fold_dir / "frozen_routing_policy.json"
            summary_path = fold_dir / "fold_summary.json"

            candidate_table.to_csv(candidate_path, index=False, encoding="utf-8")
            pred_frame.to_parquet(pred_path, index=False, engine="pyarrow")
            package = {
                "experiment_id": "EXP3_FAJC_NLI_ROUTER_V1_2",
                "outer_fold": int(fold),
                "representation": "frozen_multilingual_nli_evidence_claim_features_v1_2",
                "feature_columns": NLI_FEATURE_COLS,
                "classifier": model,
                "classifier_config": classifier_cfg,
                "threshold": threshold,
                "threshold_candidates": grid,
                "threshold_selection_objective": EXPECTED_OBJECTIVE,
                "routing_policy": "if max(P_ANI,P_CON) >= threshold route to argmax(ANI,CON); otherwise NONE",
                "feature_table_sha256": sha256_file(feature_path),
                "source_artifact_sha256": sha256_file(source_path),
                "feature_manifest_sha256": sha256_file(feature_manifest_path),
                "feature_audit_sha256": sha256_file(audit_path),
                "development_rows": int(len(dev)),
                "calibration_rows": int(len(cal)),
                "outer_test_used": False,
            }
            joblib.dump(package, package_path, compress=3)
            json_dump(policy_path, {
                "experiment_id": "EXP3_FAJC_NLI_ROUTER_V1_2",
                "outer_fold": int(fold),
                "threshold": threshold,
                "threshold_grid": grid,
                "threshold_selection_objective": EXPECTED_OBJECTIVE,
                "threshold_selected_on": "this outer fold's calibration partition only",
                "classifier_fit_on": "this outer fold's development partition only",
                "routing_rule": package["routing_policy"],
                "feature_columns": NLI_FEATURE_COLS,
                "features_sha256": sha256_file(feature_path),
                "outer_test_used": False,
            })
            json_dump(summary_path, {
                "outer_fold": int(fold),
                "status": "THRESHOLD_SELECTED_PENDING_AUDIT",
                "development_rows": int(len(dev)),
                "calibration_rows": int(len(cal)),
                "development_query_count": int(dev["query_id"].nunique()),
                "calibration_query_count": int(cal["query_id"].nunique()),
                "development_class_counts": {label: int((dev["router_target"].astype(str) == label).sum()) for label in LABELS},
                "calibration_class_counts": {label: int((cal["router_target"].astype(str) == label).sum()) for label in LABELS},
                "selected_threshold": threshold,
                "calibration_selection_balanced_accuracy": float(selected["balanced_accuracy"]),
                "calibration_selection_macro_f1": float(selected["macro_f1"]),
                "calibration_selection_special_route_rate": float(selected["special_route_rate"]),
                "calibration_metrics_are_selection_metrics_not_unbiased_test_estimates": True,
                "outer_test_used": False,
                "files": {
                    candidate_path.name: sha256_file(candidate_path),
                    pred_path.name: sha256_file(pred_path),
                    package_path.name: sha256_file(package_path),
                    policy_path.name: sha256_file(policy_path),
                },
            })
            fold_summaries.append({
                "outer_fold": int(fold),
                "development_rows": int(len(dev)),
                "calibration_rows": int(len(cal)),
                "selected_threshold": threshold,
                "calibration_selection_balanced_accuracy": float(selected["balanced_accuracy"]),
                "calibration_selection_macro_f1": float(selected["macro_f1"]),
                "calibration_selection_special_route_rate": float(selected["special_route_rate"]),
                "development_class_counts": {label: int((dev["router_target"].astype(str) == label).sum()) for label in LABELS},
                "calibration_class_counts": {label: int((cal["router_target"].astype(str) == label).sum()) for label in LABELS},
                "artifacts": {
                    "nli_router.joblib": sha256_file(package_path),
                    "nli_calibration_predictions.parquet": sha256_file(pred_path),
                    "nli_threshold_candidates.csv": sha256_file(candidate_path),
                    "frozen_routing_policy.json": sha256_file(policy_path),
                    "fold_summary.json": sha256_file(summary_path),
                },
            })
            all_predictions.append(pred_frame.assign(outer_fold=fold))
            print(
                f"Fold {fold}: dev={len(dev)}, calibration={len(cal)}, "
                f"threshold={threshold:.2f}, selection BA={selected['balanced_accuracy']:.3f}, "
                f"macro-F1={selected['macro_f1']:.3f}, route rate={selected['special_route_rate']:.3f}"
            )

        all_pred_path = temp_dir / "nli_calibration_predictions_all_folds.parquet"
        all_candidate_path = temp_dir / "nli_threshold_candidates_all_folds.csv"
        all_cal = pd.concat(all_predictions, ignore_index=True)
        all_cal.to_parquet(all_pred_path, index=False, engine="pyarrow")
        all_candidates = []
        for fold in range(5):
            tab = pd.read_csv(temp_dir / f"outer_fold_{fold}" / "nli_threshold_candidates.csv")
            tab.insert(0, "outer_fold", fold)
            all_candidates.append(tab)
        pd.concat(all_candidates, ignore_index=True).to_csv(all_candidate_path, index=False, encoding="utf-8")

        global_manifest = {
            "experiment_id": "EXP3_FAJC_NLI_ROUTER_V1_2",
            "status": "CALIBRATION_POLICY_SELECTED_PENDING_AUDIT",
            "source_artifact_path": str(source_path.resolve()),
            "source_artifact_sha256": sha256_file(source_path),
            "feature_directory": str(feature_dir.resolve()),
            "feature_table_sha256": sha256_file(feature_path),
            "feature_manifest_sha256": sha256_file(feature_manifest_path),
            "feature_audit_sha256": sha256_file(audit_path),
            "training_manifest_sha256": sha256_file(training_manifest_path),
            "classifier": classifier_cfg,
            "feature_columns": NLI_FEATURE_COLS,
            "threshold_selection": {
                "candidate_grid": grid,
                "objective": EXPECTED_OBJECTIVE,
                "calibration_only": True,
                "calibration_labels_used_for_model_fit": False,
            },
            "fit_policy": "fit one router per outer fold on that fold's development rows only",
            "feature_policy": "frozen NLI feature extractor; no feature selection performed on calibration",
            "outer_test_artifact_loaded": False,
            "outer_test_labels_or_predictions_used": False,
            "calibration_selection_metrics_are_unbiased_final_estimates": False,
            "outer_fold_summaries": fold_summaries,
            "files": {
                all_pred_path.name: sha256_file(all_pred_path),
                all_candidate_path.name: sha256_file(all_candidate_path),
            },
        }
        json_dump(temp_dir / "nli_router_calibration_manifest.json", global_manifest)
        outdir.parent.mkdir(parents=True, exist_ok=True)
        if outdir.exists() and any(outdir.iterdir()):
            raise FileExistsError(f"Output directory became non-empty during calibration: {outdir.resolve()}")
        if outdir.exists():
            outdir.rmdir()
        temp_dir.rename(outdir)
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise

    print("\nCalibration policy selection complete.")
    print(f"Output: {outdir.resolve()}")
    print("Status: CALIBRATION_POLICY_SELECTED_PENDING_AUDIT")
    print("Calibration metrics were used for threshold selection; they are not unbiased performance estimates.")
    print("No outer-test artifact, label, or prediction was loaded.")
    return {"output_dir": str(outdir.resolve()), "fold_summaries": fold_summaries}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-dir", default=str(FEATURE_ROOT))
    parser.add_argument("--input-artifact", default=str(SOURCE_ARTIFACT))
    parser.add_argument("--training-manifest", default=str(TRAINING_MANIFEST))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
