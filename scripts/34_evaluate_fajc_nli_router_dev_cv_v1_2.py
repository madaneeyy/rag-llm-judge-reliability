#!/usr/bin/env python
"""Development-only query-grouped CV for FAJC v1.2 NLI features.

Compares NLI features, existing frozen embedding features, and a TF-IDF baseline on
identical inner StratifiedGroupKFold splits. It never opens an outer-test artifact.
The feature table must be full extraction and must pass the independent auditor first.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import joblib
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

FEATURE_ROOT = Path("experiments/runs/fajc_rag/router_v1_2_nli")
SOURCE_ARTIFACT = Path("experiments/runs/fajc_rag/development/fajc_development_calibration.parquet")
TRAINING_MANIFEST = Path("experiments/runs/fajc_rag/routers_v1_candidate_preserving/fajc_router_training_manifest.json")
EMBEDDING_ROOT = Path("experiments/runs/fajc_rag/routers_v1_candidate_preserving")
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
METRICS = [
    "balanced_accuracy", "macro_f1", "ANI_recall", "CON_recall", "NONE_recall",
    "ANI_vs_NONE_auc", "ANI_ovr_auc", "ANI_average_precision",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_dump(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def make_vectorizer(cfg: dict[str, Any]) -> TfidfVectorizer:
    dtype_name = str(cfg.get("dtype", "float32")).lower()
    dtype_map = {"float32": np.float32, "float64": np.float64}
    if dtype_name not in dtype_map:
        raise ValueError(f"Unsupported frozen TF-IDF dtype: {dtype_name}")
    ngram_range = tuple(cfg.get("ngram_range", [1, 2]))
    if len(ngram_range) != 2:
        raise ValueError(f"Invalid ngram_range: {ngram_range}")
    return TfidfVectorizer(
        lowercase=bool(cfg.get("lowercase", True)),
        max_features=cfg.get("max_features"),
        min_df=cfg.get("min_df", 1),
        ngram_range=ngram_range,
        sublinear_tf=bool(cfg.get("sublinear_tf", False)),
        dtype=dtype_map[dtype_name],
    )


def make_classifier(cfg: dict[str, Any]) -> LogisticRegression:
    return LogisticRegression(
        C=float(cfg["C"]),
        solver=str(cfg["solver"]),
        max_iter=int(cfg["max_iter"]),
        class_weight=cfg["class_weight"],
        random_state=int(cfg["random_state"]),
    )


def ordered_proba(model: Any, matrix: Any) -> np.ndarray:
    raw = model.predict_proba(matrix)
    classes = [int(c) for c in model.classes_]
    if set(classes) != {0, 1, 2}:
        raise ValueError(f"Unexpected trained classes: {classes}")
    column = {cls: i for i, cls in enumerate(classes)}
    result = raw[:, [column[0], column[1], column[2]]]
    if not np.isfinite(result).all() or not np.allclose(result.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("Invalid predicted probabilities")
    return result


def evaluate(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    prediction = p.argmax(axis=1)
    if set(np.unique(y)) != {0, 1, 2}:
        raise ValueError("Metrics require every router class in the evaluated partition")
    ani_none = np.isin(y, [LABEL_TO_ID["ANI"], LABEL_TO_ID["NONE"]])
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
        "macro_f1": float(f1_score(y, prediction, labels=[0, 1, 2], average="macro", zero_division=0)),
        "ANI_recall": float(np.mean(prediction[y == LABEL_TO_ID["ANI"]] == LABEL_TO_ID["ANI"])),
        "CON_recall": float(np.mean(prediction[y == LABEL_TO_ID["CON"]] == LABEL_TO_ID["CON"])),
        "NONE_recall": float(np.mean(prediction[y == LABEL_TO_ID["NONE"]] == LABEL_TO_ID["NONE"])),
        "ANI_vs_NONE_auc": float(roc_auc_score((y[ani_none] == LABEL_TO_ID["ANI"]).astype(int), p[ani_none, LABEL_TO_ID["ANI"]])),
        "ANI_ovr_auc": float(roc_auc_score((y == LABEL_TO_ID["ANI"]).astype(int), p[:, LABEL_TO_ID["ANI"]])),
        "ANI_average_precision": float(average_precision_score((y == LABEL_TO_ID["ANI"]).astype(int), p[:, LABEL_TO_ID["ANI"]])),
    }


def evaluate_run(args: argparse.Namespace) -> dict[str, Any]:
    feature_dir = Path(args.feature_dir)
    feature_manifest_path = feature_dir / "nli_feature_manifest.json"
    independent_audit_path = feature_dir / "nli_features_independent_audit.json"
    feature_path = feature_dir / "nli_features.parquet"
    if not feature_manifest_path.exists() or not independent_audit_path.exists() or not feature_path.exists():
        raise FileNotFoundError("Full feature artifact/manifest/independent audit missing. Extract and audit first.")
    fmanifest = json.loads(feature_manifest_path.read_text(encoding="utf-8"))
    audit = json.loads(independent_audit_path.read_text(encoding="utf-8"))
    if fmanifest.get("run_mode") != "full" or fmanifest.get("status") != "FEATURES_AUDITED_PASS":
        raise ValueError("Only a full extraction that passed the independent audit can be evaluated; smoke output is not eligible.")
    if audit.get("status") != "PASS" or audit.get("run_mode") != "full":
        raise ValueError("Independent feature audit must PASS in full mode before evaluation.")
    if fmanifest.get("independent_audit_json_sha256") != sha256_file(independent_audit_path):
        raise ValueError("Feature manifest points to a different independent audit report.")

    source_path = Path(args.input_artifact)
    if sha256_file(source_path) != EXPECTED_SOURCE_SHA256:
        raise ValueError("Frozen source artifact SHA-256 mismatch.")
    if sha256_file(source_path) != fmanifest.get("input_artifact_sha256"):
        raise ValueError("Feature manifest source hash does not match source artifact.")
    if sha256_file(feature_path) != fmanifest.get("feature_file_sha256"):
        raise ValueError("NLI feature file hash does not match feature manifest.")

    source = pd.read_parquet(source_path)
    features = pd.read_parquet(feature_path)
    training_manifest = json.loads(Path(args.training_manifest).read_text(encoding="utf-8"))
    classifier_cfg = training_manifest["classifier"]
    tfidf_cfg = training_manifest["tfidf_ablation"]

    missing_features = set(NLI_FEATURE_COLS) - set(features.columns)
    if missing_features:
        raise ValueError(f"Missing NLI features: {sorted(missing_features)}")
    if features[KEY_COLS].duplicated().any():
        raise ValueError("NLI feature identities are not unique.")

    results: list[dict[str, Any]] = []
    oof_rows: list[dict[str, Any]] = []
    started = time.time()
    all_fold_run_records: list[dict[str, Any]] = []

    print("=" * 105)
    print("FAJC V1.2 — NLI VS EMBEDDING VS TF-IDF")
    print("Five query-grouped inner folds within each outer-fold DEVELOPMENT partition.")
    print("Calibration used only to create the existing feature source; not used in CV.")
    print("No outer-test artifact, label or prediction is loaded.")
    print("=" * 105)

    for outer_fold in range(5):
        fold_dir = EMBEDDING_ROOT / f"outer_fold_{outer_fold}"
        part = source.loc[
            source["outer_evaluation_fold"].eq(outer_fold)
            & source["fajc_partition"].eq("development")
        ].reset_index(drop=True)
        # Identity join verifies the feature table maps uniquely back to each eligible DEV row.
        joined = part.merge(features, on=KEY_COLS, how="left", validate="many_to_one", suffixes=("", "_feature"))
        if len(joined) != len(part) or joined[NLI_FEATURE_COLS].isna().any().any():
            raise ValueError(f"Fold {outer_fold}: NLI feature join failed or is incomplete.")

        X_nli = joined[NLI_FEATURE_COLS].to_numpy(dtype=float)
        X_emb = np.load(fold_dir / "embedding_development_embeddings.npy", mmap_mode="r")
        if len(part) != X_emb.shape[0]:
            raise ValueError(f"Fold {outer_fold}: embedding/source row count mismatch.")
        texts = part["router_input_text"].fillna("").astype(str).to_numpy()
        if any(not s.strip() for s in texts):
            raise ValueError(f"Fold {outer_fold}: empty router text.")
        y_text = part["router_target"].astype(str).to_numpy()
        if set(y_text) != set(LABEL_TO_ID):
            raise ValueError(f"Fold {outer_fold}: missing/unknown router target(s): {set(y_text)}")
        y = np.asarray([LABEL_TO_ID[x] for x in y_text], dtype=int)
        groups = part["query_id"].astype(str).to_numpy()
        emb_reference = joblib.load(fold_dir / "embedding_router.joblib")["classifier"]

        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
        probs = {
            "NLI": np.full((len(part), 3), np.nan, dtype=float),
            "Embedding": np.full((len(part), 3), np.nan, dtype=float),
            "TF-IDF": np.full((len(part), 3), np.nan, dtype=float),
        }
        seen = np.zeros(len(part), dtype=np.int32)
        print(f"\n{'-' * 105}\nOUTER FOLD {outer_fold} | development rows={len(part)}")

        for inner_fold, (train_idx, valid_idx) in enumerate(splitter.split(np.zeros(len(part)), y, groups)):
            if set(groups[train_idx]) & set(groups[valid_idx]):
                raise ValueError(f"Query leakage in outer {outer_fold}, inner {inner_fold}.")
            if set(np.unique(y[train_idx])) != {0, 1, 2}:
                raise ValueError(f"Training subset missing class in outer {outer_fold}, inner {inner_fold}.")

            nli_model = make_classifier(classifier_cfg)
            nli_model.fit(X_nli[train_idx], y[train_idx])
            probs["NLI"][valid_idx] = ordered_proba(nli_model, X_nli[valid_idx])

            emb_model = clone(emb_reference)
            emb_model.fit(X_emb[train_idx], y[train_idx])
            probs["Embedding"][valid_idx] = ordered_proba(emb_model, X_emb[valid_idx])

            vectorizer = make_vectorizer(tfidf_cfg)
            X_train_text = vectorizer.fit_transform(texts[train_idx])
            X_valid_text = vectorizer.transform(texts[valid_idx])
            text_model = make_classifier(classifier_cfg)
            text_model.fit(X_train_text, y[train_idx])
            probs["TF-IDF"][valid_idx] = ordered_proba(text_model, X_valid_text)
            seen[valid_idx] += 1

            print(
                f"  Inner {inner_fold}: train={len(train_idx)}, valid={len(valid_idx)}, "
                f"train_queries={len(set(groups[train_idx]))}, "
                f"valid_queries={len(set(groups[valid_idx]))}, "
                f"TF-IDF_features={X_train_text.shape[1]}"
            )

        if not np.all(seen == 1):
            raise ValueError("Each source development row must receive exactly one OOF prediction.")

        for method, p in probs.items():
            if not np.isfinite(p).all():
                raise ValueError(f"Missing/nonfinite OOF predictions for {method}.")
            metric = evaluate(y, p)
            results.append({"outer_fold": outer_fold, "method": method, "n_rows": len(part), **metric})
            pred = p.argmax(axis=1)
            cm = confusion_matrix(y, pred, labels=[0, 1, 2])
            print(
                f"  {method:9s} | BA={metric['balanced_accuracy']:.3f} "
                f"| MacroF1={metric['macro_f1']:.3f} "
                f"| ANI R={metric['ANI_recall']:.3f} "
                f"| CON R={metric['CON_recall']:.3f} "
                f"| NONE R={metric['NONE_recall']:.3f} "
                f"| ANI/NONE AUC={metric['ANI_vs_NONE_auc']:.3f} "
                f"| ANI OVR AUC={metric['ANI_ovr_auc']:.3f} "
                f"| ANI AP={metric['ANI_average_precision']:.3f}"
            )
            for idx, row in part.iterrows():
                oof_rows.append({
                    "outer_fold": int(outer_fold),
                    "method": method,
                    "query_id": str(row["query_id"]),
                    "query_key": str(row["query_key"]),
                    "language": str(row["language"]),
                    "sentence_id": int(row["sentence_id"]),
                    "router_target": str(row["router_target"]),
                    "prediction": str(ID_TO_LABEL[int(pred[idx])]),
                    "p_ANI": float(p[idx, 0]),
                    "p_CON": float(p[idx, 1]),
                    "p_NONE": float(p[idx, 2]),
                })

    result_df = pd.DataFrame(results)
    summary_rows = []
    for method, group in result_df.groupby("method", sort=False):
        row: dict[str, Any] = {"method": method}
        for metric in METRICS:
            row[f"mean_{metric}"] = float(group[metric].mean())
            row[f"sd_{metric}"] = float(group[metric].std(ddof=1))
        summary_rows.append(row)
    summary_df = pd.DataFrame(summary_rows)
    print("\n" + "=" * 105)
    print("DEVELOPMENT OOF SUMMARY — UNWEIGHTED MEAN ACROSS FIVE OUTER-FOLD DEVELOPMENT PARTITIONS")
    print(summary_df[["method"] + [f"mean_{m}" for m in METRICS]].round(3).to_string(index=False))

    outdir = Path(args.output_dir) if args.output_dir else FEATURE_ROOT / "development_cv"
    if outdir.exists() and any(outdir.iterdir()):
        raise FileExistsError(
            f"Development CV output already exists: {outdir.resolve()}. "
            "Preserve it; choose a new --output-dir for a repeat."
        )
    outdir.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix=f".{outdir.name}.tmp-", dir=outdir.parent))
    try:
        results_path = temp_dir / "development_cv_fold_metrics.csv"
        summary_path = temp_dir / "development_cv_summary.csv"
        predictions_path = temp_dir / "development_cv_oof_predictions.parquet"
        result_df.to_csv(results_path, index=False, encoding="utf-8")
        summary_df.to_csv(summary_path, index=False, encoding="utf-8")
        oof_df = pd.DataFrame(oof_rows)
        oof_df.to_parquet(predictions_path, index=False, engine="pyarrow")
        manifest = {
            "experiment_id": "EXP3_FAJC_NLI_ROUTER_V1_2",
            "status": "DEVELOPMENT_CV_COMPLETE_PENDING_REVIEW",
            "source_artifact_sha256": sha256_file(source_path),
            "feature_manifest_sha256": sha256_file(feature_manifest_path),
            "feature_table_sha256": sha256_file(feature_path),
            "independent_feature_audit_sha256": sha256_file(independent_audit_path),
            "nli_feature_columns": NLI_FEATURE_COLS,
            "methods_compared": ["NLI", "Embedding", "TF-IDF"],
            "splitter": "StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)",
            "group_key": "query_id",
            "outer_evaluation_folds": 5,
            "router_classifier": classifier_cfg,
            "tfidf_configuration": tfidf_cfg,
            "threshold_selection_performed": False,
            "calibration_rows_used_for_training_or_CV": False,
            "outer_test_artifact_loaded": False,
            "outer_test_labels_or_predictions_used": False,
            "oof_rows_per_method": int(len(source[source["fajc_partition"].eq("development")])),
            "oof_predictions_rows": int(len(oof_df)),
            "development_source_rows_across_folds": int(len(source[source["fajc_partition"].eq("development")])),
            "feature_records": int(len(features)),
            "files": {
                results_path.name: sha256_file(results_path),
                summary_path.name: sha256_file(summary_path),
                predictions_path.name: sha256_file(predictions_path),
            },
            "elapsed_seconds": round(time.time() - started, 3),
        }
        json_dump(temp_dir / "development_cv_manifest.json", manifest)
        if outdir.exists() and any(outdir.iterdir()):
            raise FileExistsError(f"Output directory became non-empty during evaluation: {outdir}")
        if outdir.exists():
            outdir.rmdir()
        temp_dir.rename(outdir)
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise

    print(f"\nCV artifacts written to: {outdir.resolve()}")
    print("These are development-only results; no calibration threshold was selected.")
    return {"results": results, "summary": summary_rows, "output_dir": str(outdir.resolve())}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-dir", default=str(FEATURE_ROOT))
    parser.add_argument("--input-artifact", default=str(SOURCE_ARTIFACT))
    parser.add_argument("--training-manifest", default=str(TRAINING_MANIFEST))
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    evaluate_run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
