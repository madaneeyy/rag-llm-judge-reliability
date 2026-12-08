#!/usr/bin/env python3
"""FAJC v1.2 outer-test NLI feature extraction.

Uses the frozen v1.2 NLI model and the existing, audited passage-windowing and
feature aggregation functions. Reads only canonical text/identity columns,
query-index metadata, and frozen split assignments. It never loads benchmark
label columns or invokes any judge/verifier API.

Two-phase use:
  python fajc_outer_test_nli_extract_v1_2.py --preflight-only
  python fajc_outer_test_nli_extract_v1_2.py --run --batch-size 4 --cpu-threads 4

The output directory must not already exist. Extraction writes a new artifact
with an explicit pending-independent-audit status.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path.cwd()
CANONICAL = Path("data/processed/memerag_ext_canonical.parquet")
QUERY_INDEX = Path("data/processed/memerag_ext_query_index.parquet")
ASSIGNMENTS = Path("splits/memerag_ext_nested_assignments.parquet")
SPLIT_MANIFEST = Path("splits/memerag_ext_nested_manifest.json")
EXPECTED_ASSIGNMENTS_SHA256 = "a5691dcb56fc793bd6356c27ce766fdbc930456176771f20713e53ae45f39164"
EXPECTED_QUERY_INDEX_SHA256 = "b78b53349ad05096e9769fdc8521ce92459c78a481251d863f2184508f56a9f2"
DEV_CAL = Path("experiments/runs/fajc_rag/development/fajc_development_calibration.parquet")
EXPECTED_DEV_CAL_SHA256 = "a9269f7d7071dd3ee3b3d7e919d29d7ff8df6e18f8db435629ce8c64f9714511"
POLICY_ROOT = Path("experiments/runs/fajc_rag/router_v1_2_nli_calibration_policy")
OUTPUT_DIR = Path("experiments/runs/fajc_rag/outer_test_nli_features_v1_2")
EXTRACTOR_PATH = Path("scripts/32_extract_fajc_nli_features_v1_2.py")
EXPECTED_FOLD_ROWS = {0: 274, 1: 277, 2: 271, 3: 261, 4: 269}

CANONICAL_COLS = ["language", "query_id", "sentence_id", "query", "context_json", "sentence"]
QUERY_COLS = ["language", "query_id", "query_key", "context_group_id"]
ASSIGNMENT_COLS = ["language", "query_id", "query_key", "context_group_id", "outer_fold"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def norm(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    s = str(value).strip()
    if s.endswith(".0") and s[:-2].lstrip("-").isdigit():
        s = s[:-2]
    return s


def make_key(language: Any, query_id: Any, sentence_id: Any) -> tuple[str, str, str]:
    return (norm(language).upper(), norm(query_id), norm(sentence_id))


def load_existing_extractor():
    path = EXTRACTOR_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Existing audited extractor missing: {path.resolve()}")
    spec = importlib.util.spec_from_file_location("fajc_existing_nli_v1_2", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import existing extractor at {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    expected_model = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
    expected_revision = "8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c"
    if module.MODEL_ID != expected_model or module.MODEL_REVISION != expected_revision:
        raise RuntimeError("Existing extractor model/revision differs from the frozen v1.2 contract.")
    return module


def read_sources(extractor):
    required = [CANONICAL, QUERY_INDEX, ASSIGNMENTS, SPLIT_MANIFEST, DEV_CAL]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Required input missing: {path.resolve()}")

    split_manifest = json.loads(SPLIT_MANIFEST.read_text(encoding="utf-8"))
    if split_manifest.get("status") != "PASS":
        raise RuntimeError("Nested split manifest does not have status PASS.")
    if split_manifest.get("seed") != 42 or split_manifest.get("n_folds") != 5:
        raise RuntimeError("Unexpected split seed or fold count.")
    if split_manifest.get("expected_queries") != 750 or split_manifest.get("expected_sentence_rows") != 1352:
        raise RuntimeError("Unexpected benchmark size in split manifest.")

    assignment_hash = sha256_file(ASSIGNMENTS)
    query_hash = sha256_file(QUERY_INDEX)
    if assignment_hash != EXPECTED_ASSIGNMENTS_SHA256:
        raise RuntimeError(f"Split-assignment hash mismatch: {assignment_hash}")
    if query_hash != EXPECTED_QUERY_INDEX_SHA256:
        raise RuntimeError(f"Query-index hash mismatch: {query_hash}")
    if split_manifest.get("assignments", {}).get("sha256") != assignment_hash:
        raise RuntimeError("Split manifest does not match the assignments parquet hash.")
    if split_manifest.get("query_index", {}).get("sha256") != query_hash:
        raise RuntimeError("Split manifest does not match the query-index parquet hash.")

    dev_cal_hash = sha256_file(DEV_CAL)
    if dev_cal_hash != EXPECTED_DEV_CAL_SHA256:
        raise RuntimeError(f"Frozen DEV/CAL hash mismatch: {dev_cal_hash}")

    # Select only text and identity fields. No gold-label or label-derived column is read.
    canonical = pd.read_parquet(CANONICAL, columns=CANONICAL_COLS)
    query_index = pd.read_parquet(QUERY_INDEX, columns=QUERY_COLS)
    assignments = pd.read_parquet(ASSIGNMENTS, columns=ASSIGNMENT_COLS)

    if len(canonical) != 1352:
        raise RuntimeError(f"Expected 1352 canonical sentence rows, found {len(canonical)}")
    if canonical[CANONICAL_COLS].isna().any().any():
        raise RuntimeError("Nulls found in canonical text/identity fields.")
    canonical_keys = [
        make_key(r.language, r.query_id, r.sentence_id)
        for r in canonical.itertuples(index=False)
    ]
    if len(canonical_keys) != len(set(canonical_keys)):
        raise RuntimeError("Canonical language/query/sentence identities are not unique.")
    if canonical["query"].astype(str).str.strip().eq("").any():
        raise RuntimeError("Empty query text found.")
    if canonical["sentence"].astype(str).str.strip().eq("").any():
        raise RuntimeError("Empty candidate sentence found.")

    for frame, label in ((query_index, "query index"), (assignments, "split assignments")):
        if frame[["language", "query_id"]].isna().any().any():
            raise RuntimeError(f"Null language/query_id in {label}.")
        keys = [make_key(r.language, r.query_id, 0)[:2] for r in frame.itertuples(index=False)]
        if len(keys) != len(set(keys)):
            raise RuntimeError(f"Duplicate language/query identity in {label}.")

    # Validate metadata join before attaching frozen outer-fold labels.
    qmap = query_index.rename(columns={"context_group_id": "query_context_group_id"})
    joined = canonical.merge(qmap, on=["language", "query_id"], how="left", validate="many_to_one", indicator=True)
    if not joined["_merge"].eq("both").all():
        raise RuntimeError("Some canonical rows have no matching query-index row.")
    joined = joined.drop(columns=["_merge"])

    amap = assignments.rename(columns={"context_group_id": "split_context_group_id"})
    joined = joined.merge(amap, on=["language", "query_id", "query_key"], how="left", validate="many_to_one", indicator=True)
    if not joined["_merge"].eq("both").all():
        raise RuntimeError("Some canonical rows have no matching outer split assignment.")
    joined = joined.drop(columns=["_merge"])

    if not (joined["query_context_group_id"].astype(str) == joined["split_context_group_id"].astype(str)).all():
        raise RuntimeError("query_index context_group_id differs from split-assignment context_group_id.")
    if joined[["query_key", "query_context_group_id", "split_context_group_id", "outer_fold"]].isna().any().any():
        raise RuntimeError("Missing query/fold/context-group metadata after identity joins.")
    # The existing, independently audited windowing function expects this column name.
    joined["context_group_id"] = joined["query_context_group_id"]
    if joined["outer_fold"].isna().any():
        raise RuntimeError("Some canonical sentence rows lack an outer fold.")
    joined["outer_fold"] = joined["outer_fold"].astype(int)
    if set(joined["outer_fold"].unique()) != set(EXPECTED_FOLD_ROWS):
        raise RuntimeError("Outer fold IDs are not exactly 0..4.")

    counts = joined.groupby("outer_fold").size().to_dict()
    if counts != EXPECTED_FOLD_ROWS:
        raise RuntimeError(f"Outer-test fold row counts differ from locked expectations: {counts}")
    query_counts = joined.groupby("outer_fold")["query_id"].nunique().to_dict()
    if query_counts != {fold: 150 for fold in range(5)}:
        raise RuntimeError(f"Outer-test fold query counts differ from 150 each: {query_counts}")
    if joined["query_key"].nunique() != 750:
        raise RuntimeError("Expected 750 unique query keys across outer-test source rows.")

    # Check all context arrays before loading the NLI model.
    for row in joined.itertuples(index=False):
        passages = extractor.parse_context(row.context_json, f"{row.language}/{row.query_id}/{row.sentence_id}")
        if len(passages) != 5 or any(not p.strip() for p in passages):
            raise RuntimeError(f"Invalid five-passage context: {row.language}/{row.query_id}/{row.sentence_id}")

    # Verify all frozen fold policies and their expected thresholds/feature hashes.
    expected_thresholds = {0: 0.52, 1: 0.34, 2: 0.40, 3: 0.38, 4: 0.36}
    dev_feature_hash = "55daa2b39a29a9884510258a51f90a58131e0a6927d339e822049b6c5b2d5b92"
    calibration_audit_path = Path("experiments/runs/fajc_rag/router_v1_2_nli_calibration_policy/nli_router_calibration_independent_audit.json")
    audit = json.loads(calibration_audit_path.read_text(encoding="utf-8"))
    if audit.get("status") != "PASS" or audit.get("problems") != []:
        raise RuntimeError("Frozen calibration-policy independent audit is not PASS with zero problems.")
    if audit.get("outer_test_used_by_audit") is not False:
        raise RuntimeError("Calibration-policy audit does not affirm outer-test embargo.")
    if audit.get("feature_table_sha256") != dev_feature_hash:
        raise RuntimeError("Calibration-policy audit feature hash differs from frozen development feature hash.")
    policy_info = {}
    for fold, threshold in expected_thresholds.items():
        folder = POLICY_ROOT / f"outer_fold_{fold}"
        policy_path = folder / "frozen_routing_policy.json"
        router_path = folder / "nli_router.joblib"
        if not policy_path.is_file() or not router_path.is_file():
            raise FileNotFoundError(f"Frozen policy/router missing for fold {fold}.")
        policy = json.loads(policy_path.read_text(encoding="utf-8"))
        if policy.get("outer_fold") != fold:
            raise RuntimeError(f"Fold ID mismatch in policy for fold {fold}.")
        if abs(float(policy.get("threshold", -999)) - threshold) > 1e-12:
            raise RuntimeError(f"Threshold mismatch in frozen policy for fold {fold}.")
        if policy.get("features_sha256") != dev_feature_hash:
            raise RuntimeError(f"Feature hash mismatch in frozen policy for fold {fold}.")
        if policy.get("outer_test_used") is not False:
            raise RuntimeError(f"Frozen policy claims outer-test use for fold {fold}.")
        policy_info[fold] = {
            "threshold": threshold,
            "policy_sha256": sha256_file(policy_path),
            "router_sha256": sha256_file(router_path),
        }

    # Existing DEV/CAL artifact must remain label-disjoint from the new outer-test rows.
    devcal = pd.read_parquet(DEV_CAL, columns=["language", "query_id", "sentence_id", "outer_evaluation_fold", "fajc_partition"])
    if not set(devcal["fajc_partition"].astype(str)).issubset({"development", "calibration"}):
        raise RuntimeError("DEV/CAL artifact contains an unexpected partition name.")
    for fold in range(5):
        test_keys = {
            make_key(r.language, r.query_id, r.sentence_id)
            for r in joined.loc[joined["outer_fold"].eq(fold), ["language", "query_id", "sentence_id"]].itertuples(index=False)
        }
        fold_devcal = devcal[devcal["outer_evaluation_fold"].astype(int).eq(fold)]
        devcal_keys = {
            make_key(r.language, r.query_id, r.sentence_id)
            for r in fold_devcal[["language", "query_id", "sentence_id"]].drop_duplicates().itertuples(index=False)
        }
        if test_keys & devcal_keys:
            raise RuntimeError(f"Outer fold {fold} overlaps with its DEV/CAL identities.")
        expected_complement = {
            make_key(r.language, r.query_id, r.sentence_id)
            for r in joined.loc[joined["outer_fold"].ne(fold), ["language", "query_id", "sentence_id"]].itertuples(index=False)
        }
        if devcal_keys != expected_complement:
            raise RuntimeError(f"Fold {fold} DEV/CAL identities do not exactly equal the outer-test complement.")
        expected_train_complement = 750 - 150
        if fold_devcal["query_id"].nunique() != expected_train_complement:
            raise RuntimeError(f"Fold {fold} DEV/CAL partition does not contain 600 training-side queries.")

    joined = joined.sort_values(["outer_fold", "language", "query_id", "sentence_id"], kind="mergesort").reset_index(drop=True)
    return joined, {
        "canonical_parquet_sha256": sha256_file(CANONICAL),
        "query_index_sha256": query_hash,
        "assignments_sha256": assignment_hash,
        "split_manifest_sha256": sha256_file(SPLIT_MANIFEST),
        "dev_cal_sha256": dev_cal_hash,
        "feature_columns": [
            f"nli_{cls}_{stat}"
            for cls in ["entailment", "neutral", "contradiction"]
            for stat in ["max", "mean", "top2_mean", "min", "std"]
        ],
        "fold_rows": {str(k): int(v) for k, v in counts.items()},
        "policy_info": policy_info,
        "split_manifest": split_manifest,
    }


def print_preflight(joined: pd.DataFrame, meta: dict[str, Any], extractor, output_dir: Path) -> None:
    print("=" * 92)
    print("FAJC OUTER-TEST NLI FEATURE EXTRACTION — PREFLIGHT")
    print("Text/identity fields only; no labels read; no model inference; no files written")
    print("=" * 92)
    print(f"Working directory: {Path.cwd()}")
    print(f"Outer-test rows: {len(joined)}; unique sentence identities: {len(joined)}")
    print(f"Pinned model: {extractor.MODEL_ID}@{extractor.MODEL_REVISION}")
    print(f"Window tokens / overlap: {extractor.PASSAGE_WINDOW_TOKENS} / {extractor.PASSAGE_WINDOW_OVERLAP_TOKENS}")
    print(f"NLI features: {len(meta['feature_columns'])}")
    print("Fold row counts:")
    for fold in range(5):
        print(f"  fold {fold}: {meta['fold_rows'][str(fold)]} rows; threshold={meta['policy_info'][fold]['threshold']:.2f}")
    print("Frozen policy SHA-256s:")
    for fold in range(5):
        info = meta["policy_info"][fold]
        print(f"  fold {fold}: policy={info['policy_sha256']} router={info['router_sha256']}")
    print(f"Proposed output directory: {output_dir.resolve()}")
    print(f"Output directory currently absent: {not output_dir.exists()}")
    cached, snapshot = extractor.check_local_model_cache(extractor.MODEL_ID, extractor.MODEL_REVISION)
    print(f"Exact pinned NLI model cached: {cached}")
    if cached:
        print(f"Cached snapshot: {snapshot}")
    else:
        print("The run would need model download/network access; use --run only when that is acceptable.")
    print("PREFLIGHT PASS. No inference or output writes performed.")


def run_extraction(joined: pd.DataFrame, meta: dict[str, Any], extractor, output_dir: Path,
                   batch_size: int, cpu_threads: int) -> None:
    if output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite an existing path: {output_dir.resolve()}. "
            "Choose a new output directory only after deciding how to preserve previous artifacts."
        )
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    cached, snapshot = extractor.check_local_model_cache(extractor.MODEL_ID, extractor.MODEL_REVISION)
    if not cached:
        raise RuntimeError(
            "Pinned NLI model revision is not cached locally. This script refuses implicit network downloads. "
            "Please cache the pinned revision deliberately, then rerun."
        )

    print("Loading existing frozen NLI model and tokenizer from the local cache...", flush=True)
    tokenizer, model, label_to_index, max_seq_length, torch = extractor.load_nli_model(
        batch_size=batch_size, cpu_threads=cpu_threads
    )
    if label_to_index != {"entailment": 0, "neutral": 1, "contradiction": 2}:
        raise RuntimeError(f"Unexpected pinned-model label map: {label_to_index}")

    started = time.time()
    task_rows: list[dict[str, Any]] = []
    passage_meta: list[dict[str, Any]] = []
    feature_meta: list[dict[str, Any]] = []
    premises: list[str] = []
    hypotheses: list[str] = []

    for record_order, row in enumerate(joined.itertuples(index=False), start=0):
        identity = [str(row.language).upper(), str(row.query_id), int(row.sentence_id)]
        record_id = hashlib.sha256(json.dumps(identity, ensure_ascii=False).encode("utf-8")).hexdigest()
        tasks, passage_summaries = extractor.make_windows_for_record(
            row=row, record_id=record_id, record_order=record_order,
            tokenizer=tokenizer, max_seq_length=max_seq_length,
        )
        for item in tasks:
            item["outer_fold"] = int(row.outer_fold)
        for item in passage_summaries:
            item["outer_fold"] = int(row.outer_fold)
        task_rows.extend(tasks)
        passage_meta.extend(passage_summaries)
        premises.extend(item["premise_text"] for item in tasks)
        hypotheses.extend(item["hypothesis_text"] for item in tasks)
        feature_meta.append({
            "nli_record_id": record_id,
            "language": str(row.language).upper(),
            "query_id": str(row.query_id),
            "sentence_id": int(row.sentence_id),
            "query_key": str(row.query_key),
            "context_group_id": int(row.context_group_id),
            "outer_fold": int(row.outer_fold),
            "nli_hypothesis_sha256": extractor.sha256_text(str(row.sentence).strip()),
            "nli_sentence_token_count": int(len(tokenizer(str(row.sentence).strip(), add_special_tokens=False)["input_ids"])),
        })
        if (record_order + 1) % 50 == 0 or record_order + 1 == len(joined):
            print(f"Prepared pairs: {record_order + 1}/{len(joined)} records; {len(task_rows)} windows", flush=True)

    if not task_rows:
        raise RuntimeError("No NLI windows generated.")

    progress_every = max(batch_size * 25, batch_size)
    for start in range(0, len(task_rows), batch_size):
        end = min(start + batch_size, len(task_rows))
        batch = tokenizer(
            premises[start:end], hypotheses[start:end], padding=True,
            truncation=False, return_tensors="pt",
        )
        if int(batch["input_ids"].shape[1]) > max_seq_length:
            raise RuntimeError(f"Batch padded width exceeds model limit: {batch['input_ids'].shape[1]} > {max_seq_length}")
        batch = {key: value.to("cpu") for key, value in batch.items()}
        with torch.inference_mode():
            logits = model(**batch).logits
            probabilities = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        semantic = np.column_stack([
            probabilities[:, label_to_index["entailment"]],
            probabilities[:, label_to_index["neutral"]],
            probabilities[:, label_to_index["contradiction"]],
        ])
        if not np.isfinite(semantic).all() or not np.allclose(semantic.sum(axis=1), 1.0, atol=1e-5):
            raise RuntimeError("Invalid NLI probability rows.")
        for offset, values in enumerate(semantic):
            task_rows[start + offset]["p_entailment"] = float(values[0])
            task_rows[start + offset]["p_neutral"] = float(values[1])
            task_rows[start + offset]["p_contradiction"] = float(values[2])
        if end == len(task_rows) or end % progress_every == 0:
            print(f"NLI inference: {end}/{len(task_rows)} windows", flush=True)

    windows = pd.DataFrame(task_rows).drop(columns=["premise_text", "hypothesis_text"])
    passages_out = []
    for summary in passage_meta:
        group = windows.loc[
            windows["nli_record_id"].eq(summary["nli_record_id"])
            & windows["passage_index"].eq(summary["passage_index"])
        ]
        if group.empty:
            raise RuntimeError("Missing window predictions for a passage.")
        item = dict(summary)
        for cls in ("entailment", "neutral", "contradiction"):
            scores = group[f"p_{cls}"].to_numpy(dtype=float)
            item[f"nli_passage_{cls}_max_window"] = float(scores.max())
            item[f"nli_passage_{cls}_mean_window"] = float(scores.mean())
        passages_out.append(item)
    passage_scores = pd.DataFrame(passages_out)

    feature_rows = []
    for meta_row in feature_meta:
        group = passage_scores.loc[
            passage_scores["nli_record_id"].eq(meta_row["nli_record_id"])
        ].sort_values("passage_index")
        if len(group) != 5 or group["passage_index"].astype(int).tolist() != list(range(5)):
            raise RuntimeError(f"Record {meta_row['nli_record_id']} does not have exactly five ordered passages.")
        feature = {k: v for k, v in meta_row.items() if k not in {"nli_sentence_token_count", "nli_hypothesis_sha256"}}
        feature["nli_sentence_token_count"] = meta_row["nli_sentence_token_count"]
        feature["nli_total_windows"] = int(windows[windows["nli_record_id"].eq(meta_row["nli_record_id"])].shape[0])
        feature["nli_total_passage_tokens"] = int(group["passage_token_count"].sum())
        for cls in ("entailment", "neutral", "contradiction"):
            values = group[f"nli_passage_{cls}_max_window"].to_numpy(dtype=float)
            ordered = np.sort(values)[::-1]
            feature[f"nli_{cls}_max"] = float(ordered[0])
            feature[f"nli_{cls}_mean"] = float(values.mean())
            feature[f"nli_{cls}_top2_mean"] = float(ordered[:2].mean())
            feature[f"nli_{cls}_min"] = float(values.min())
            feature[f"nli_{cls}_std"] = float(values.std(ddof=0))
        feature_rows.append(feature)
    features = pd.DataFrame(feature_rows)

    feature_columns = meta["feature_columns"]
    if features["nli_record_id"].duplicated().any():
        raise RuntimeError("Duplicate NLI record IDs in feature output.")
    if len(features) != 1352 or len(set(features["outer_fold"].astype(int))) != 5:
        raise RuntimeError("Unexpected total feature rows or fold coverage.")
    if not np.isfinite(features[feature_columns].to_numpy(dtype=float)).all():
        raise RuntimeError("Non-finite aggregated feature values.")
    if any(col.startswith("gold_") or "label" in col.lower() for col in features.columns):
        raise RuntimeError("Forbidden label-like column in feature output.")

    temp_dir = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.tmp-", dir=str(output_dir.parent)))
    try:
        feature_path = temp_dir / "nli_features.parquet"
        passage_path = temp_dir / "nli_passage_scores.parquet"
        window_path = temp_dir / "nli_window_audit.parquet"
        features.to_parquet(feature_path, index=False, engine="pyarrow")
        passage_scores.to_parquet(passage_path, index=False, engine="pyarrow")
        windows.to_parquet(window_path, index=False, engine="pyarrow")

        manifest = {
            "experiment_id": "EXP3_FAJC_NLI_ROUTER_V1_2_OUTER_TEST",
            "status": "OUTER_TEST_FEATURES_EXTRACTED_PENDING_INDEPENDENT_AUDIT",
            "run_mode": "outer_test",
            "input_canonical_path": str(CANONICAL.resolve()),
            "canonical_parquet_sha256": meta["canonical_parquet_sha256"],
            "query_index_path": str(QUERY_INDEX.resolve()),
            "query_index_sha256": meta["query_index_sha256"],
            "assignments_path": str(ASSIGNMENTS.resolve()),
            "assignments_sha256": meta["assignments_sha256"],
            "split_manifest_sha256": meta["split_manifest_sha256"],
            "dev_cal_source_sha256": meta["dev_cal_sha256"],
            "source_columns_loaded": CANONICAL_COLS,
            "gold_label_columns_loaded": False,
            "gold_labels_used_for_feature_extraction": False,
            "outer_test_text_was_processed": True,
            "outer_test_labels_or_predictions_used": False,
            "records_processed": int(len(features)),
            "records_by_outer_fold": {str(k): int(v) for k, v in features.groupby("outer_fold").size().to_dict().items()},
            "nli_window_rows": int(len(windows)),
            "nli_passage_rows": int(len(passage_scores)),
            "model_id": extractor.MODEL_ID,
            "model_revision": extractor.MODEL_REVISION,
            "model_id2label": {str(k): str(v) for k, v in model.config.id2label.items()},
            "semantic_label_to_model_index": label_to_index,
            "model_num_labels": int(model.config.num_labels),
            "torch_version": str(torch.__version__),
            "transformers_version": __import__("transformers").__version__,
            "device": "cpu",
            "cpu_threads": int(cpu_threads),
            "batch_size": int(batch_size),
            "max_sequence_length": int(max_seq_length),
            "passage_window_tokens": int(extractor.PASSAGE_WINDOW_TOKENS),
            "passage_window_overlap_tokens": int(extractor.PASSAGE_WINDOW_OVERLAP_TOKENS),
            "pair_direction": "premise=context passage window; hypothesis=candidate sentence",
            "passages_per_record": 5,
            "window_aggregation": "maximum of each NLI class probability across windows within a passage",
            "record_aggregation": "across five passage maxima: max, mean, top-2 mean, min, population standard deviation for each NLI class",
            "feature_columns": feature_columns,
            "features_include_gold_labels": False,
            "frozen_nli_model_trained_or_finetuned": False,
            "calibration_used_for_feature_selection": False,
            "fold_policy_fingerprints": {str(k): v for k, v in meta["policy_info"].items()},
            "feature_file": feature_path.name,
            "feature_file_sha256": sha256_file(feature_path),
            "passage_file": passage_path.name,
            "passage_file_sha256": sha256_file(passage_path),
            "window_file": window_path.name,
            "window_file_sha256": sha256_file(window_path),
            "elapsed_seconds": round(time.time() - started, 3),
            "host_platform": platform.platform(),
            "python_version": sys.version.split()[0],
            "independent_audit_status": "PENDING",
            "note": "Outer-test features only. Do not compute metrics or call verifiers until an independent audit passes.",
        }
        (temp_dir / "nli_feature_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        if output_dir.exists():
            raise FileExistsError(f"Output directory appeared during extraction: {output_dir}")
        temp_dir.rename(output_dir)
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise

    print("\n" + "=" * 92)
    print(f"Extraction finished: {output_dir.resolve()}")
    print(f"Feature rows: {len(features)}; passage rows: {len(passage_scores)}; NLI windows: {len(windows)}")
    print("Manifest status: OUTER_TEST_FEATURES_EXTRACTED_PENDING_INDEPENDENT_AUDIT")
    print("Do not run verifier calls or calculate performance metrics until a separate independent audit passes.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight-only", action="store_true", help="Validate sources/policies/cache; no inference or writes.")
    mode.add_argument("--run", action="store_true", help="Run CPU NLI inference and write new outer-test feature artifacts.")
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--cpu-threads", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.batch_size < 1 or args.cpu_threads < 1:
        raise SystemExit("--batch-size and --cpu-threads must be positive integers.")

    if Path.cwd().resolve() != ROOT.resolve():
        raise RuntimeError("Unexpected working directory.")
    extractor = load_existing_extractor()
    joined, meta = read_sources(extractor)
    output_dir = Path(args.output_dir)
    if output_dir.exists():
        raise FileExistsError(
            f"Output path already exists: {output_dir.resolve()}. The script refuses to overwrite it."
        )
    print_preflight(joined, meta, extractor, output_dir)
    if args.preflight_only:
        return 0
    run_extraction(joined, meta, extractor, output_dir, args.batch_size, args.cpu_threads)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
