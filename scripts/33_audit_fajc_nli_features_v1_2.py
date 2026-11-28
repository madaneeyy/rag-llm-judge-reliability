#!/usr/bin/env python
"""Independent structural audit for FAJC Router v1.2 NLI feature artifacts.

The auditor never loads the NLI weights, fits a classifier, or reads an outer-test artifact.
The pinned tokenizer must already be cached; this script will not download it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

MODEL_ID = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
MODEL_REVISION = "8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c"
INPUT_ARTIFACT = Path("experiments/runs/fajc_rag/development/fajc_development_calibration.parquet")
EXPECTED_INPUT_SHA256 = "a9269f7d7071dd3ee3b3d7e919d29d7ff8df6e18f8db435629ce8c64f9714511"
DEFAULT_FEATURE_DIR = Path("experiments/runs/fajc_rag/router_v1_2_nli")
KEY_COLS = ["language", "query_id", "sentence_id"]
FEATURE_CLASSES = ["entailment", "neutral", "contradiction"]
STAT_NAMES = ["max", "mean", "top2_mean", "min", "std"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def identity_record_id(language: Any, query_id: Any, sentence_id: Any) -> str:
    identity = [str(language).upper(), str(query_id), int(sentence_id)]
    return hashlib.sha256(json.dumps(identity, ensure_ascii=False).encode("utf-8")).hexdigest()


def parse_context(value: Any, label: str) -> list[str]:
    obj = json.loads(value) if isinstance(value, str) else value
    if not isinstance(obj, list) or len(obj) != 5:
        raise ValueError(f"{label}: expected exactly 5 context passages")
    out = []
    for i, item in enumerate(obj):
        if not isinstance(item, dict) or not isinstance(item.get("text"), str):
            raise ValueError(f"{label}: invalid passage schema at index {i}")
        text = item["text"].strip()
        if not text:
            raise ValueError(f"{label}: empty context passage at index {i}")
        out.append(text)
    return out


def audit(feature_dir: Path, source_path: Path, allow_smoke: bool) -> dict[str, Any]:
    manifest_path = feature_dir / "nli_feature_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Feature manifest missing: {manifest_path.resolve()}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    mode = manifest.get("run_mode")
    if mode not in {"full", "smoke"}:
        raise ValueError(f"Unknown run_mode in manifest: {mode!r}")
    if mode == "smoke" and not allow_smoke:
        raise ValueError("This is a smoke artifact. Pass --allow-smoke only to audit the smoke test.")
    if manifest.get("experiment_id") != "EXP3_FAJC_NLI_ROUTER_V1_2":
        raise ValueError("Unexpected experiment ID.")
    if manifest.get("model_id") != MODEL_ID or manifest.get("model_revision") != MODEL_REVISION:
        raise ValueError("Pinned model identity/revision mismatch.")
    if manifest.get("outer_test_artifact_loaded") is not False:
        raise ValueError("Manifest does not affirm outer-test artifact embargo.")
    if manifest.get("outer_test_labels_or_predictions_used") is not False:
        raise ValueError("Manifest does not affirm outer-test label/prediction embargo.")
    if manifest.get("features_include_gold_labels") is not False:
        raise ValueError("Feature artifact is declared to include gold labels.")
    if manifest.get("gold_labels_used_for_feature_extraction") is not False:
        raise ValueError("Manifest says gold labels were used during feature extraction.")

    source_hash = sha256_file(source_path)
    if source_hash != EXPECTED_INPUT_SHA256 or source_hash != manifest.get("input_artifact_sha256"):
        raise ValueError("Frozen DEV/CAL source artifact hash mismatch.")

    feature_path = feature_dir / str(manifest["feature_file"])
    passage_path = feature_dir / str(manifest["passage_file"])
    window_path = feature_dir / str(manifest["window_file"])
    for path, key in [
        (feature_path, "feature_file_sha256"),
        (passage_path, "passage_file_sha256"),
        (window_path, "window_file_sha256"),
    ]:
        if not path.exists():
            raise FileNotFoundError(path)
        if sha256_file(path) != manifest.get(key):
            raise ValueError(f"SHA-256 mismatch for {path.name}")

    source = pd.read_parquet(source_path)
    for col in KEY_COLS + ["context_json", "sentence", "query_key", "context_group_id", "language"]:
        if col not in source.columns:
            raise ValueError(f"Source missing required column {col}")
    unique = source.drop_duplicates(subset=KEY_COLS, keep="first").reset_index(drop=True)
    source_by_id: dict[str, Any] = {}
    for row in unique.itertuples(index=False):
        rid = identity_record_id(row.language, row.query_id, row.sentence_id)
        source_by_id[rid] = row

    features = pd.read_parquet(feature_path)
    passages = pd.read_parquet(passage_path)
    windows = pd.read_parquet(window_path)
    feature_columns = list(manifest.get("feature_columns", []))
    expected_features = [
        f"nli_{cls}_{stat}"
        for cls in FEATURE_CLASSES for stat in STAT_NAMES
    ]
    if feature_columns != expected_features:
        raise ValueError(f"Unexpected feature definition: {feature_columns}")
    if not set(feature_columns).issubset(features.columns):
        raise ValueError("Feature table is missing one or more declared feature columns.")
    if features["nli_record_id"].duplicated().any():
        raise ValueError("Duplicate nli_record_id in feature table.")
    feature_ids = set(features["nli_record_id"].astype(str))
    if not feature_ids.issubset(source_by_id):
        raise ValueError("Feature table contains record IDs not found in source DEV/CAL artifact.")
    if mode == "full" and feature_ids != set(source_by_id):
        raise ValueError(
            f"Full extraction must have all {len(source_by_id)} unique identities; "
            f"features have {len(feature_ids)}."
        )
    if len(features) != int(manifest.get("records_processed", -1)):
        raise ValueError("Feature row count disagrees with manifest.")
    if len(windows) != int(manifest.get("nli_window_rows", -1)):
        raise ValueError("Window row count disagrees with manifest.")
    if len(passages) != int(manifest.get("nli_passage_rows", -1)):
        raise ValueError("Passage row count disagrees with manifest.")
    if not np.isfinite(features[feature_columns].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite feature values.")
    if set(passages["nli_record_id"].astype(str)) != feature_ids:
        raise ValueError("Passage score record IDs do not exactly match feature record IDs.")
    if set(windows["nli_record_id"].astype(str)) != feature_ids:
        raise ValueError("Window audit record IDs do not exactly match feature record IDs.")
    values = features[feature_columns].to_numpy(dtype=float)
    if (values < -1e-7).any() or (values > 1.0 + 1e-7).any():
        raise ValueError("Feature value outside [0,1].")

    # Independent recomputation of aggregate features from per-passage scores.
    for _, feature in features.iterrows():
        group = passages.loc[passages["nli_record_id"].astype(str).eq(str(feature["nli_record_id"]))]
        if len(group) != 5 or sorted(group["passage_index"].astype(int).tolist()) != list(range(5)):
            raise ValueError(f"Record {feature['nli_record_id']} does not have 5 passage rows.")
        group = group.sort_values("passage_index")
        for cls in FEATURE_CLASSES:
            col = f"nli_passage_{cls}_max_window"
            v = group[col].to_numpy(dtype=float)
            ordered = np.sort(v)[::-1]
            expected = {
                f"nli_{cls}_max": float(ordered[0]),
                f"nli_{cls}_mean": float(v.mean()),
                f"nli_{cls}_top2_mean": float(ordered[:2].mean()),
                f"nli_{cls}_min": float(v.min()),
                f"nli_{cls}_std": float(v.std(ddof=0)),
            }
            for key, value in expected.items():
                if abs(float(feature[key]) - value) > 1e-6:
                    raise ValueError(f"Feature aggregation mismatch for {feature['nli_record_id']} / {key}")

    # Check five passages per feature record and verify each window maps to source text,
    # contains the full candidate hypothesis, respects model length, and covers token ranges.
    for _, feature in features.iterrows():
        rid = str(feature["nli_record_id"])
        source_row = source_by_id[rid]
        expected_rid = identity_record_id(source_row.language, source_row.query_id, source_row.sentence_id)
        if rid != expected_rid:
            raise ValueError("Record key hash mismatch.")
        if str(feature["query_key"]) != str(source_row.query_key):
            raise ValueError(f"Feature query_key mismatch for {rid}")
        if int(feature["context_group_id"]) != int(source_row.context_group_id):
            raise ValueError(f"Feature context_group_id mismatch for {rid}")

    # Tokenizer is local-only: independent alignment check must not cause any download.
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, use_fast=True,
            trust_remote_code=False, local_files_only=True,
        )
    except Exception as exc:
        raise RuntimeError(
            "Pinned tokenizer is not available in the local cache. Run the extractor's smoke test first; "
            "this audit deliberately does not download models."
        ) from exc
    if not getattr(tokenizer, "is_fast", False):
        raise RuntimeError("Independent audit requires a fast tokenizer.")

    required_window_cols = {
        "nli_record_id", "passage_index", "window_index", "passage_token_count",
        "window_start_token", "window_end_token", "context_char_start", "context_char_end",
        "nli_pair_tokens", "max_seq_length", "premise_sha256", "hypothesis_sha256",
        "p_entailment", "p_neutral", "p_contradiction",
    }
    missing = required_window_cols - set(windows.columns)
    if missing:
        raise ValueError(f"Window audit missing columns: {sorted(missing)}")
    prob = windows[["p_entailment", "p_neutral", "p_contradiction"]].to_numpy(dtype=float)
    if not np.isfinite(prob).all() or not np.allclose(prob.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("Invalid window probability rows.")
    if (windows["nli_pair_tokens"].astype(int) > windows["max_seq_length"].astype(int)).any():
        raise ValueError("A window exceeds its documented model input limit.")

    windows_by_group = {
        (str(rid), int(pidx)): group.copy()
        for (rid, pidx), group in windows.groupby(["nli_record_id", "passage_index"], sort=False)
    }
    for rid in feature_ids:
        row = source_by_id[rid]
        candidate = str(row.sentence).strip()
        passages_text = parse_context(row.context_json, rid)
        for passage_index, passage_text in enumerate(passages_text):
            group = windows_by_group.get((rid, passage_index))
            if group is None or group.empty:
                raise ValueError(f"Missing windows for {rid}, passage {passage_index}")
            enc = tokenizer(
                passage_text, add_special_tokens=False, truncation=False,
                return_offsets_mapping=True,
            )
            offsets = [
                (int(start), int(end))
                for start, end in enc["offset_mapping"]
                if int(end) > int(start)
            ]
            expected_token_count = len(offsets)
            if not (group["passage_token_count"].astype(int) == expected_token_count).all():
                raise ValueError(f"Passage token-count mismatch for {rid}, passage {passage_index}")
            coverage = np.zeros(expected_token_count, dtype=np.int16)
            seen_windows = set()
            for _, w in group.iterrows():
                s = int(w["window_start_token"])
                e = int(w["window_end_token"])
                cs = int(w["context_char_start"])
                ce = int(w["context_char_end"])
                wi = int(w["window_index"])
                if wi in seen_windows:
                    raise ValueError(f"Duplicate window index for {rid}, passage {passage_index}")
                seen_windows.add(wi)
                if not (0 <= s < e <= expected_token_count):
                    raise ValueError(f"Invalid token interval for {rid}, passage {passage_index}")
                if (cs, ce) != (offsets[s][0], offsets[e - 1][1]):
                    raise ValueError(f"Character/token offset mismatch for {rid}, passage {passage_index}, window {wi}")
                premise_chunk = passage_text[cs:ce]
                if sha256_text(premise_chunk) != str(w["premise_sha256"]):
                    raise ValueError(f"Premise hash mismatch for {rid}, passage {passage_index}, window {wi}")
                if sha256_text(candidate) != str(w["hypothesis_sha256"]):
                    raise ValueError(f"Hypothesis hash mismatch for {rid}, passage {passage_index}, window {wi}")
                pair_len = len(tokenizer(
                    premise_chunk, candidate, add_special_tokens=True,
                    truncation=False, padding=False,
                )["input_ids"])
                if pair_len != int(w["nli_pair_tokens"]):
                    raise ValueError(f"Pair token-count mismatch for {rid}, passage {passage_index}, window {wi}")
                coverage[s:e] += 1
            if expected_token_count == 0 or np.any(coverage == 0):
                raise ValueError(f"Uncovered context tokens for {rid}, passage {passage_index}")

    result = {
        "experiment_id": "EXP3_FAJC_NLI_ROUTER_V1_2",
        "status": "PASS",
        "run_mode": mode,
        "feature_directory": str(feature_dir.resolve()),
        "input_artifact_sha256": source_hash,
        "n_source_unique_records": int(len(unique)),
        "n_feature_records": int(len(features)),
        "n_passage_rows": int(len(passages)),
        "n_window_rows": int(len(windows)),
        "all_records_have_5_passages": True,
        "all_context_token_ranges_covered": True,
        "candidate_hypothesis_hashes_verified": True,
        "passage_window_hashes_verified": True,
        "pair_token_counts_recomputed": True,
        "aggregate_features_recomputed": True,
        "gold_labels_in_features": False,
        "outer_test_used": False,
        "problems": [],
    }
    report_path = feature_dir / "nli_features_independent_audit.json"
    report_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md = [
        "# FAJC v1.2 NLI Feature Independent Audit",
        "",
        f"- Status: **{result['status']}**",
        f"- Mode: `{mode}`",
        f"- Source unique records: {len(unique)}",
        f"- Feature rows: {len(features)}",
        f"- Passage rows: {len(passages)}",
        f"- NLI window rows: {len(windows)}",
        "- Exact pinned model revision verified against manifest.",
        "- Source artifact and output SHA-256 hashes verified.",
        "- Each record has exactly five passage rows.",
        "- Context token coverage and character/token offset correspondence independently checked.",
        "- Premise/candidate hashes and pair token counts independently rechecked.",
        "- Feature aggregation independently recomputed from passage scores.",
        "- Gold labels were not included in or used for NLI feature extraction.",
        "- Outer-test artifact, labels, and predictions were not loaded or used.",
        "",
    ]
    md_path = feature_dir / "nli_features_independent_audit.md"
    md_path.write_text("\n".join(md), encoding="utf-8")
    # Mark the immutable feature bytes as audited; only the manifest status/report pointers change.
    manifest["status"] = "FEATURES_AUDITED_PASS" if mode == "full" else "SMOKE_AUDITED_PASS_NOT_FOR_EVALUATION"
    manifest["independent_audit_status"] = "PASS"
    manifest["independent_audit_json"] = report_path.name
    manifest["independent_audit_json_sha256"] = sha256_file(report_path)
    manifest["independent_audit_markdown"] = md_path.name
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-dir", default=str(DEFAULT_FEATURE_DIR))
    parser.add_argument("--input-artifact", default=str(INPUT_ARTIFACT))
    parser.add_argument("--allow-smoke", action="store_true", help="Audit a limited smoke artifact; does not authorize evaluation.")
    args = parser.parse_args()
    result = audit(Path(args.feature_dir), Path(args.input_artifact), args.allow_smoke)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
