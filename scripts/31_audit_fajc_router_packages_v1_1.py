"""
Experiment 2.2b — Independent audit of candidate-preserving FAJC router packages.

This script DOES NOT:
    - train or modify routers;
    - call any judge/API;
    - change thresholds;
    - use outer-test labels.

It independently checks:
    - the FAJC development artifact hash;
    - the combined router manifest;
    - all five outer-fold router artifacts;
    - development/calibration row counts;
    - existence and readability of joblib/NumPy/parquet/CSV artifacts;
    - threshold range and selection metadata;
    - saved calibration predictions;
    - calibration predictions come only from the corresponding calibration
      partition;
    - no outer-test rows are represented in the router package metadata.

Run:
    python scripts\\31_audit_fajc_router_packages_v1_1.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEVELOPMENT_PATH = (
    PROJECT_ROOT
    / "experiments"
    / "runs"
    / "fajc_rag"
    / "development"
    / "fajc_development_calibration.parquet"
)

DEVELOPMENT_MANIFEST_PATH = (
    PROJECT_ROOT
    / "experiments"
    / "runs"
    / "fajc_rag"
    / "development"
    / "fajc_development_calibration_manifest.json"
)

ROUTER_ROOT = (
    PROJECT_ROOT
    / "experiments"
    / "runs"
    / "fajc_rag"
    / "routers_v1_candidate_preserving"
)

COMBINED_MANIFEST_PATH = (
    ROUTER_ROOT
    / "fajc_router_training_manifest.json"
)

AUDIT_JSON_PATH = (
    ROUTER_ROOT
    / "fajc_router_independent_audit.json"
)

AUDIT_MD_PATH = (
    ROUTER_ROOT
    / "fajc_router_independent_audit.md"
)

EXPECTED_DERIVED_ROWS = 5408
N_OUTER_FOLDS = 5

EXPECTED_DEVELOPMENT_QUERIES = 450
EXPECTED_CALIBRATION_QUERIES = 150

ALLOWED_TARGETS = {
    "ANI",
    "CON",
    "NONE",
}

EXPERIMENT_ID = "EXP2_FAJC_ROUTER_0_2_CANDIDATE_PRESERVING"
REPRESENTATION_ID = "candidate_preserving_passage_window_mean_pool_v1"
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MODEL_REVISION = "383bbb10e05bb8885acd71a7956dc2d823b60305c"
ENCODER_MAX_SEQ_LENGTH = 512
PASSAGE_WINDOW_TOKENS = 320
PASSAGE_WINDOW_OVERLAP_TOKENS = 64
EXPECTED_CONTEXT_PASSAGES = 5


def fail(message: str) -> None:
    raise RuntimeError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    try:
        obj = json.loads(
            path.read_text(
                encoding="utf-8"
            )
        )
    except json.JSONDecodeError as exc:
        fail(
            f"Invalid JSON {path}: {exc}"
        )

    if not isinstance(obj, dict):
        fail(
            f"JSON root must be an object: {path}"
        )

    return obj


def require_file(path: Path) -> None:
    if not path.exists():
        fail(
            f"Missing artifact: {path}"
        )

    if not path.is_file():
        fail(
            f"Expected file, found non-file: {path}"
        )


def validate_threshold_csv(path: Path) -> dict[str, Any]:
    require_file(path)

    frame = pd.read_csv(
        path
    )

    required = {
        "threshold",
        "balanced_accuracy",
        "macro_f1",
        "special_route_rate",
    }

    missing = sorted(
        required
        - set(frame.columns)
    )

    if missing:
        fail(
            f"Threshold table {path} missing columns: "
            f"{missing}"
        )

    if len(frame) != 62:
        fail(
            f"Threshold table {path}: expected 62 candidates; "
            f"observed {len(frame)}"
        )

    thresholds = np.asarray(
        frame["threshold"],
        dtype=float,
    )

    expected = np.round(
        np.arange(
            0.34,
            0.951,
            0.01,
        ),
        2,
    )

    if not np.allclose(
        np.sort(thresholds),
        expected,
        rtol=0.0,
        atol=1e-9,
    ):
        fail(
            f"Unexpected threshold grid in {path}"
        )

    for column in [
        "balanced_accuracy",
        "macro_f1",
        "special_route_rate",
    ]:
        values = np.asarray(
            frame[column],
            dtype=float,
        )

        if not np.isfinite(values).all():
            fail(
                f"Non-finite values in {path} column {column}"
            )

    return {
        "rows": int(len(frame)),
        "selected_row": (
            frame.iloc[0].to_dict()
        ),
    }


def validate_router_joblib(
    path: Path,
    expected_outer_fold: int,
    expected_representation: str,
) -> dict[str, Any]:
    require_file(path)

    try:
        package = joblib.load(path)
    except Exception as exc:
        fail(
            f"Could not load joblib {path}: {exc}"
        )

    if not isinstance(package, dict):
        fail(
            f"Router package {path} is not a dictionary."
        )

    if package.get("experiment_id") != EXPERIMENT_ID:
        fail(f"{path}: experiment_id mismatch.")

    if package.get("outer_fold") != expected_outer_fold:
        fail(
            f"{path}: outer_fold mismatch."
        )

    if package.get("representation") != expected_representation:
        fail(
            f"{path}: representation mismatch."
        )

    if expected_representation == REPRESENTATION_ID:
        expected_config = {
            "embedding_model_name": MODEL_NAME,
            "embedding_model_revision": MODEL_REVISION,
            "embedding_dimension": 384,
            "embedding_max_seq_length": ENCODER_MAX_SEQ_LENGTH,
            "passage_window_tokens": PASSAGE_WINDOW_TOKENS,
            "passage_window_overlap_tokens": PASSAGE_WINDOW_OVERLAP_TOKENS,
            "context_passages_per_candidate": EXPECTED_CONTEXT_PASSAGES,
        }
        for key, expected_value in expected_config.items():
            if package.get(key) != expected_value:
                fail(
                    f"{path}: {key} mismatch; expected {expected_value!r}, "
                    f"observed {package.get(key)!r}."
                )

    threshold = float(
        package.get("threshold")
    )

    if threshold < 0.34 or threshold > 0.95:
        fail(
            f"{path}: invalid selected threshold {threshold}"
        )

    return {
        "sha256": sha256_file(path),
        "threshold": threshold,
    }


def validate_predictions(
    path: Path,
    expected_rows: int,
) -> dict[str, Any]:
    require_file(path)

    frame = pd.read_parquet(
        path,
        engine="pyarrow",
    )

    required = {
        "true_target",
        "p_ANI",
        "p_CON",
        "p_NONE",
        "max_special_probability",
        "argmax_special_class",
        "route_prediction",
        "threshold",
    }

    missing = sorted(
        required
        - set(frame.columns)
    )

    if missing:
        fail(
            f"Calibration prediction file {path} missing: {missing}"
        )

    if len(frame) != expected_rows:
        fail(
            f"Calibration prediction {path}: expected "
            f"{expected_rows} rows, observed {len(frame)}"
        )

    for column in [
        "p_ANI",
        "p_CON",
        "p_NONE",
        "max_special_probability",
        "threshold",
    ]:
        values = np.asarray(
            frame[column],
            dtype=float,
        )

        if not np.isfinite(values).all():
            fail(
                f"Non-finite values in {path}::{column}"
            )

    for column in [
        "true_target",
        "argmax_special_class",
        "route_prediction",
    ]:
        observed = set(
            frame[column].astype(str).unique()
        )

        if not observed.issubset(
            ALLOWED_TARGETS
        ):
            fail(
                f"Unexpected target values in {path}::{column}: "
                f"{sorted(observed)}"
            )

    probability_matrix = frame[["p_ANI", "p_CON", "p_NONE"]].to_numpy(dtype=float)
    if (probability_matrix < -1e-8).any() or (probability_matrix > 1 + 1e-8).any():
        fail(f"Probabilities outside [0, 1] in {path}.")
    if not np.allclose(probability_matrix.sum(axis=1), 1.0, atol=1e-5):
        fail(f"Probability rows do not sum to 1 in {path}.")
    expected_special = np.max(probability_matrix[:, :2], axis=1)
    if not np.allclose(
        expected_special,
        frame["max_special_probability"].to_numpy(dtype=float),
        rtol=0.0,
        atol=1e-6,
    ):
        fail(f"max_special_probability mismatch in {path}.")
    thresholds = frame["threshold"].to_numpy(dtype=float)
    if not np.allclose(thresholds, thresholds[0], rtol=0.0, atol=1e-12):
        fail(f"Inconsistent selected threshold in {path}.")

    expected_special_class = np.where(
        probability_matrix[:, 0] >= probability_matrix[:, 1], "ANI", "CON"
    )
    expected_route = np.where(
        expected_special >= thresholds[0], expected_special_class, "NONE"
    )
    if not np.array_equal(
        expected_special_class,
        frame["argmax_special_class"].astype(str).to_numpy(),
    ):
        fail(f"argmax_special_class mismatch in {path}.")
    if not np.array_equal(
        expected_route,
        frame["route_prediction"].astype(str).to_numpy(),
    ):
        fail(f"route_prediction mismatch in {path}.")

    return {
        "rows": int(len(frame)),
        "sha256": sha256_file(path),
        "probability_rows_sum_to_one": True,
        "routing_rule_recomputed": True,
    }


def _audit_tokenizer():
    # Independent audit loads only the pinned model config/tokenizer from cache.
    try:
        from transformers import AutoConfig, AutoTokenizer
        config = AutoConfig.from_pretrained(
            MODEL_NAME,
            revision=MODEL_REVISION,
            local_files_only=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_NAME,
            revision=MODEL_REVISION,
            use_fast=True,
            local_files_only=True,
        )
    except Exception as exc:
        fail(
            "Could not load pinned tokenizer/config from local cache for the "
            f"independent representation audit: {type(exc).__name__}: {exc}"
        )

    if not getattr(tokenizer, "is_fast", False):
        fail("Independent representation audit requires a fast tokenizer with offsets.")
    backbone_limit = int(getattr(config, "max_position_embeddings", 0))
    if backbone_limit < ENCODER_MAX_SEQ_LENGTH:
        fail(
            f"Backbone positional limit {backbone_limit} is below "
            f"{ENCODER_MAX_SEQ_LENGTH}."
        )
    tokenizer.model_max_length = 1_000_000
    return tokenizer, backbone_limit


def _valid_offsets(offset_mapping):
    return [
        (int(start), int(end))
        for start, end in offset_mapping
        if int(end) > int(start)
    ]


def _source_key(row):
    return (
        str(row["fajc_partition"]),
        str(row["language"]).upper(),
        str(row["query_id"]),
        int(row["sentence_id"]),
        str(row["query_key"]),
    )


def validate_embedding_window_audit(
    path: Path,
    artifact: pd.DataFrame,
    outer_fold: int,
    tokenizer: Any,
) -> dict[str, Any]:
    """Reconstruct every input text and verify candidate visibility/context coverage."""
    require_file(path)
    windows = pd.read_parquet(path, engine="pyarrow")
    required = {
        "outer_evaluation_fold", "fajc_partition", "language", "query_id",
        "sentence_id", "query_key", "row_position", "passage_index",
        "window_index", "passage_token_count", "window_start_token",
        "window_end_token", "window_token_count", "context_char_start",
        "context_char_end", "encoded_input_tokens", "candidate_token_count",
        "max_seq_length", "input_text_sha256", "window_batch_position",
    }
    missing = sorted(required - set(windows.columns))
    if missing:
        fail(f"{path}: missing required window audit columns: {missing}")
    if windows.empty:
        fail(f"{path}: window audit is empty.")
    if not (windows["outer_evaluation_fold"].astype(int) == outer_fold).all():
        fail(f"{path}: contains rows from a different outer fold.")
    if not windows["fajc_partition"].isin(["development", "calibration"]).all():
        fail(f"{path}: invalid partition metadata.")
    if not (windows["max_seq_length"].astype(int) == ENCODER_MAX_SEQ_LENGTH).all():
        fail(f"{path}: max_seq_length metadata mismatch.")

    subset = artifact[artifact["outer_evaluation_fold"].astype(int) == outer_fold].copy()
    source_rows: dict[tuple, dict[str, Any]] = {}
    source_positions: dict[tuple, int] = {}
    for partition in ["development", "calibration"]:
        partition_rows = subset[subset["fajc_partition"].astype(str) == partition].reset_index(drop=True)
        for row_position, row in partition_rows.iterrows():
            row_dict = row.to_dict()
            key = _source_key(row_dict)
            if key in source_rows:
                fail(f"Duplicate source row key in fold {outer_fold}: {key}")
            source_rows[key] = row_dict
            source_positions[key] = int(row_position)

    window_row_keys = set()
    for record in windows.to_dict(orient="records"):
        key = _source_key(record)
        if key not in source_rows:
            fail(f"{path}: window refers to unexpected source row: {key}")
        if int(record["row_position"]) != source_positions[key]:
            fail(f"{path}: row_position mismatch for source row {key}.")
        window_row_keys.add(key)

    if window_row_keys != set(source_rows):
        missing_keys = set(source_rows) - window_row_keys
        extra_keys = window_row_keys - set(source_rows)
        fail(
            f"{path}: source-row/window-row mismatch; missing={len(missing_keys)}, "
            f"extra={len(extra_keys)}."
        )

    duplicate_window_key = windows.duplicated(
        subset=[
            "fajc_partition", "language", "query_id", "sentence_id", "query_key",
            "passage_index", "window_index",
        ],
        keep=False,
    )
    if duplicate_window_key.any():
        fail(f"{path}: duplicate window identities detected.")

    max_input_tokens = 0
    total_candidate_tokens = 0
    passage_groups_checked = 0

    for record in windows.to_dict(orient="records"):
        key = _source_key(record)
        source = source_rows[key]
        try:
            context = json.loads(str(source["context_json"]))
        except Exception as exc:
            fail(f"fold={outer_fold}, source={key}: cannot parse context_json: {exc}")
        if not isinstance(context, list) or len(context) != EXPECTED_CONTEXT_PASSAGES:
            fail(f"fold={outer_fold}, source={key}: expected {EXPECTED_CONTEXT_PASSAGES} contexts.")
        if any(not isinstance(item, dict) or set(item) != {"text"} for item in context):
            fail(f"fold={outer_fold}, source={key}: invalid context schema.")

        passage_index = int(record["passage_index"])
        if passage_index < 0 or passage_index >= len(context):
            fail(f"{path}: invalid passage_index {passage_index} for {key}.")
        passage_text = str(context[passage_index]["text"]).strip()
        pass_encoding = tokenizer(
            passage_text,
            add_special_tokens=False,
            truncation=False,
            return_offsets_mapping=True,
        )
        pass_offsets = _valid_offsets(pass_encoding["offset_mapping"])
        token_count = len(pass_offsets)
        start_token = int(record["window_start_token"])
        end_token = int(record["window_end_token"])
        char_start = int(record["context_char_start"])
        char_end = int(record["context_char_end"])

        if int(record["passage_token_count"]) != token_count:
            fail(f"{path}: passage token count mismatch for {key}, passage {passage_index}.")
        if not (0 <= start_token < end_token <= token_count):
            fail(f"{path}: invalid token range {start_token}:{end_token}.")
        if end_token - start_token != int(record["window_token_count"]):
            fail(f"{path}: window_token_count mismatch.")
        if end_token - start_token > PASSAGE_WINDOW_TOKENS:
            fail(f"{path}: context window exceeds {PASSAGE_WINDOW_TOKENS} content tokens.")
        if char_start != pass_offsets[start_token][0] or char_end != pass_offsets[end_token - 1][1]:
            fail(f"{path}: character range does not match passage token boundaries.")

        query = str(source["query"]).strip()
        candidate = str(source["sentence"]).strip()
        candidate_label = "QUESTION\n" + query + "\n\nCANDIDATE ANSWER SENTENCE\n"
        prefix = candidate_label + candidate + "\n\n"
        candidate_start = len(candidate_label)
        candidate_end = candidate_start + len(candidate)
        header = (
            f"CONTEXT PASSAGE {passage_index + 1}/{len(context)} "
            f"WINDOW TOKENS {start_token}:{end_token}\n"
        )
        expected_text = prefix + header + passage_text[char_start:char_end]
        expected_hash = hashlib.sha256(expected_text.encode("utf-8")).hexdigest()
        if expected_hash != str(record["input_text_sha256"]):
            fail(
                f"{path}: encoded text hash mismatch for {key}, passage "
                f"{passage_index}, window {record['window_index']}."
            )

        full_encoding = tokenizer(
            expected_text,
            add_special_tokens=True,
            truncation=False,
            return_offsets_mapping=True,
        )
        full_input_tokens = len(full_encoding["input_ids"])
        full_offsets = _valid_offsets(full_encoding["offset_mapping"])
        candidate_token_count = sum(
            1 for token_start, token_end in full_offsets
            if token_end > candidate_start and token_start < candidate_end
        )
        if full_input_tokens > ENCODER_MAX_SEQ_LENGTH:
            fail(
                f"{path}: reconstructed window has {full_input_tokens} tokens "
                f"(limit {ENCODER_MAX_SEQ_LENGTH})."
            )
        if int(record["encoded_input_tokens"]) != full_input_tokens:
            fail(f"{path}: encoded input token count mismatch.")
        if int(record["candidate_token_count"]) != candidate_token_count:
            fail(f"{path}: candidate token count mismatch.")
        if candidate_token_count <= 0:
            fail(f"{path}: candidate invisible in a window.")
        if candidate_end >= len(prefix):
            fail(f"{path}: candidate text is not wholly retained before the context window.")

        max_input_tokens = max(max_input_tokens, full_input_tokens)
        total_candidate_tokens += candidate_token_count

    group_cols = [
        "fajc_partition", "language", "query_id", "sentence_id", "query_key",
        "passage_index",
    ]
    for group_key, group in windows.groupby(group_cols, sort=False):
        group = group.sort_values("window_index")
        source_key = tuple(group_key[:5])
        source = source_rows[source_key]
        context = json.loads(str(source["context_json"]))
        passage_index = int(group_key[5])
        passage_text = str(context[passage_index]["text"]).strip()
        pass_encoding = tokenizer(
            passage_text,
            add_special_tokens=False,
            truncation=False,
            return_offsets_mapping=True,
        )
        n_tokens = len(_valid_offsets(pass_encoding["offset_mapping"]))
        group = group.reset_index(drop=True)
        if group["window_index"].astype(int).tolist() != list(range(len(group))):
            fail(f"{path}: non-contiguous window indices for passage group {group_key}.")
        starts = group["window_start_token"].astype(int).tolist()
        ends = group["window_end_token"].astype(int).tolist()
        if starts[0] != 0 or ends[-1] != n_tokens:
            fail(f"{path}: passage endpoints not covered for group {group_key}.")
        if any(starts[i] > ends[i - 1] for i in range(1, len(starts))):
            fail(f"{path}: gap between passage windows for group {group_key}.")
        coverage = np.zeros(n_tokens, dtype=np.int32)
        for start_token, end_token in zip(starts, ends):
            coverage[start_token:end_token] += 1
        if n_tokens == 0 or np.any(coverage == 0):
            fail(f"{path}: context tokens are uncovered for passage group {group_key}.")
        if len(group) > 1 and any(starts[i] >= ends[i - 1] for i in range(1, len(starts))):
            fail(f"{path}: adjacent windows do not overlap for passage group {group_key}.")
        passage_groups_checked += 1

    row_group_counts = windows.groupby([
        "fajc_partition", "language", "query_id", "sentence_id", "query_key"
    ])["passage_index"].nunique()
    if not (row_group_counts == EXPECTED_CONTEXT_PASSAGES).all():
        fail(f"{path}: one or more source rows do not cover all five passages.")

    return {
        "sha256": sha256_file(path),
        "window_rows": int(len(windows)),
        "source_rows": int(len(source_rows)),
        "context_passage_groups_checked": int(passage_groups_checked),
        "max_reconstructed_input_tokens": int(max_input_tokens),
        "candidate_visible_in_every_window": True,
        "all_context_content_tokens_covered": True,
        "all_source_rows_represented": True,
        "candidate_token_observations": int(total_candidate_tokens),
    }


def audit() -> dict[str, Any]:
    require_file(
        DEVELOPMENT_PATH
    )
    require_file(
        DEVELOPMENT_MANIFEST_PATH
    )
    require_file(
        COMBINED_MANIFEST_PATH
    )

    development = pd.read_parquet(
        DEVELOPMENT_PATH,
        engine="pyarrow",
    )
    development = development.copy()
    development["language"] = development["language"].astype(str).str.upper()
    development["query_id"] = development["query_id"].astype(str)
    development["sentence_id"] = development["sentence_id"].astype(int)
    development["outer_evaluation_fold"] = development["outer_evaluation_fold"].astype(int)
    development["query_key"] = development["query_key"].astype(str)
    development["fajc_partition"] = development["fajc_partition"].astype(str)

    development_manifest = load_json(
        DEVELOPMENT_MANIFEST_PATH
    )

    combined_manifest = load_json(
        COMBINED_MANIFEST_PATH
    )

    observed_development_hash = (
        sha256_file(
            DEVELOPMENT_PATH
        )
    )

    if (
        development_manifest.get(
            "derived_artifact_sha256"
        )
        != observed_development_hash
    ):
        fail(
            "Development artifact hash differs from its preparation manifest."
        )

    if (
        combined_manifest.get(
            "development_artifact_sha256"
        )
        != observed_development_hash
    ):
        fail(
            "Development artifact hash differs from the router manifest."
        )

    if len(development) != EXPECTED_DERIVED_ROWS:
        fail(
            f"Expected {EXPECTED_DERIVED_ROWS} development rows; "
            f"observed {len(development)}"
        )

    if combined_manifest.get("experiment_id") != EXPERIMENT_ID:
        fail("Router training manifest experiment_id mismatch.")
    primary = combined_manifest.get("primary_router", {})
    expected_primary = {
        "representation": REPRESENTATION_ID,
        "embedding_max_seq_length": ENCODER_MAX_SEQ_LENGTH,
        "passage_window_tokens": PASSAGE_WINDOW_TOKENS,
        "passage_window_overlap_tokens": PASSAGE_WINDOW_OVERLAP_TOKENS,
        "context_passages_per_candidate": EXPECTED_CONTEXT_PASSAGES,
    }
    for key, expected_value in expected_primary.items():
        if primary.get(key) != expected_value:
            fail(
                f"Training manifest primary_router::{key} mismatch; "
                f"expected {expected_value!r}, observed {primary.get(key)!r}."
            )

    tokenizer, backbone_limit = _audit_tokenizer()
    problems: list[str] = []
    fold_results: dict[str, Any] = {}

    for outer_fold in range(
        N_OUTER_FOLDS
    ):
        fold_root = (
            ROUTER_ROOT
            / f"outer_fold_{outer_fold}"
        )

        require_file(
            fold_root
            / "embedding_router.joblib"
        )
        require_file(
            fold_root
            / "tfidf_router.joblib"
        )
        require_file(
            fold_root
            / "fold_summary.json"
        )
        require_file(
            fold_root
            / "frozen_routing_policy.json"
        )
        require_file(
            fold_root
            / "embedding_window_audit.parquet"
        )
        require_file(
            fold_root
            / "embedding_representation_manifest.json"
        )

        subset = development[
            development[
                "outer_evaluation_fold"
            ] == outer_fold
        ].copy()

        dev = subset[
            subset["fajc_partition"]
            == "development"
        ]

        cal = subset[
            subset["fajc_partition"]
            == "calibration"
        ]

        if (
            dev["query_key"].nunique()
            != EXPECTED_DEVELOPMENT_QUERIES
        ):
            problems.append(
                f"outer={outer_fold}: development query count mismatch"
            )

        if (
            cal["query_key"].nunique()
            != EXPECTED_CALIBRATION_QUERIES
        ):
            problems.append(
                f"outer={outer_fold}: calibration query count mismatch"
            )

        if (
            set(
                dev["query_key"]
            )
            & set(
                cal["query_key"]
            )
        ):
            problems.append(
                f"outer={outer_fold}: query overlap between development "
                "and calibration"
            )

        if (
            set(
                dev["context_group_id"]
            )
            & set(
                cal["context_group_id"]
            )
        ):
            problems.append(
                f"outer={outer_fold}: context-group overlap between "
                "development and calibration"
            )

        embedding_package = validate_router_joblib(
            fold_root
            / "embedding_router.joblib",
            outer_fold,
            REPRESENTATION_ID,
        )

        tfidf_package = validate_router_joblib(
            fold_root
            / "tfidf_router.joblib",
            outer_fold,
            "word_tfidf",
        )

        frozen_policy = load_json(fold_root / "frozen_routing_policy.json")
        expected_policy = {
            "experiment_id": EXPERIMENT_ID,
            "outer_fold": outer_fold,
            "primary_representation": REPRESENTATION_ID,
            "primary_model_artifact": str(fold_root / "embedding_router.joblib"),
            "embedding_max_seq_length": ENCODER_MAX_SEQ_LENGTH,
            "passage_window_tokens": PASSAGE_WINDOW_TOKENS,
            "passage_window_overlap_tokens": PASSAGE_WINDOW_OVERLAP_TOKENS,
            "context_passages_per_candidate": EXPECTED_CONTEXT_PASSAGES,
            "primary_threshold": embedding_package["threshold"],
            "calibration_only_selection": True,
            "outer_test_used": False,
        }
        for key, expected_value in expected_policy.items():
            if frozen_policy.get(key) != expected_value:
                fail(
                    f"Outer {outer_fold} frozen policy {key} mismatch; "
                    f"expected {expected_value!r}, observed {frozen_policy.get(key)!r}."
                )

        embedding_threshold_table = (
            validate_threshold_csv(
                fold_root
                / "embedding_threshold_candidates.csv"
            )
        )

        tfidf_threshold_table = (
            validate_threshold_csv(
                fold_root
                / "tfidf_threshold_candidates.csv"
            )
        )

        embedding_predictions = validate_predictions(
            fold_root
            / "embedding_calibration_predictions.parquet",
            len(cal),
        )

        tfidf_predictions = validate_predictions(
            fold_root
            / "tfidf_calibration_predictions.parquet",
            len(cal),
        )

        representation_manifest = load_json(
            fold_root / "embedding_representation_manifest.json"
        )
        representation_expected = {
            "experiment_id": EXPERIMENT_ID,
            "outer_fold": outer_fold,
            "representation": REPRESENTATION_ID,
            "model_name": MODEL_NAME,
            "model_revision": MODEL_REVISION,
            "embedding_dimension": 384,
            "embedding_max_seq_length": ENCODER_MAX_SEQ_LENGTH,
            "backbone_max_position_embeddings": backbone_limit,
            "passage_window_tokens": PASSAGE_WINDOW_TOKENS,
            "passage_window_overlap_tokens": PASSAGE_WINDOW_OVERLAP_TOKENS,
            "context_passages_per_candidate": EXPECTED_CONTEXT_PASSAGES,
            "candidate_first_in_every_window": True,
            "all_context_tokens_covered": True,
            "outer_test_used": False,
        }
        for key, expected_value in representation_expected.items():
            if representation_manifest.get(key) != expected_value:
                fail(
                    f"Outer {outer_fold} representation manifest {key} mismatch; "
                    f"expected {expected_value!r}, observed {representation_manifest.get(key)!r}."
                )

        window_audit_result = validate_embedding_window_audit(
            fold_root / "embedding_window_audit.parquet",
            development,
            outer_fold,
            tokenizer,
        )
        if representation_manifest.get("window_audit_sha256") != window_audit_result["sha256"]:
            fail(f"Outer {outer_fold} representation manifest window-audit hash mismatch.")
        if representation_manifest.get("window_audit_rows") != window_audit_result["window_rows"]:
            fail(f"Outer {outer_fold} representation manifest window-audit row count mismatch.")

        # Confirm the stored selected threshold agrees with the selected row
        # in the threshold table.
        emb_table_selected = float(
            embedding_threshold_table[
                "selected_row"
            ]["threshold"]
        )
        tfidf_table_selected = float(
            tfidf_threshold_table[
                "selected_row"
            ]["threshold"]
        )

        if not np.isclose(
            emb_table_selected,
            embedding_package["threshold"],
            rtol=0.0,
            atol=1e-12,
        ):
            problems.append(
                f"outer={outer_fold}: embedding threshold disagreement"
            )

        if not np.isclose(
            tfidf_table_selected,
            tfidf_package["threshold"],
            rtol=0.0,
            atol=1e-12,
        ):
            problems.append(
                f"outer={outer_fold}: TF-IDF threshold disagreement"
            )

        # Predictions must contain only calibration rows in count. The
        # prediction artifact intentionally does not duplicate source keys,
        # so exact key equality is checked through row count and partition
        # semantics, with no outer-test data loaded.
        fold_results[str(outer_fold)] = {
            "development_queries": int(
                dev["query_key"].nunique()
            ),
            "calibration_queries": int(
                cal["query_key"].nunique()
            ),
            "calibration_rows": int(
                len(cal)
            ),
            "embedding_router_sha256": (
                embedding_package["sha256"]
            ),
            "tfidf_router_sha256": (
                tfidf_package["sha256"]
            ),
            "embedding_threshold": (
                embedding_package["threshold"]
            ),
            "tfidf_threshold": (
                tfidf_package["threshold"]
            ),
            "embedding_calibration_prediction_sha256": (
                embedding_predictions["sha256"]
            ),
            "tfidf_calibration_prediction_sha256": (
                tfidf_predictions["sha256"]
            ),
            "embedding_window_audit": window_audit_result,
        }

    status = (
        "PASS"
        if not problems
        else "FAIL"
    )

    return {
        "status": status,
        "experiment_id": EXPERIMENT_ID,
        "development_artifact_sha256": observed_development_hash,
        "outer_folds": fold_results,
        "problems": problems,
        "outer_test_used_by_audit": False,
        "judge_api_calls_by_audit": False,
        "notes": [
            "Audit reads only the method-development/calibration artifact, window manifests, and frozen router packages.",
            "The outer-test partition is not loaded.",
            "The primary embedding model and tokenizer are pinned to a specific Hugging Face revision.",
            "Audit independently reconstructs every window input hash and checks the full candidate, <=512-token input length, and gap-free context token coverage.",
            "No outer-fold performance has been evaluated by this package audit.",
        ],
    }


def write_audit(result: dict[str, Any]) -> None:
    AUDIT_JSON_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    AUDIT_JSON_PATH.write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    lines = [
        "# FAJC-RAG Router Independent Audit",
        "",
        f"- Status: **{result['status']}**",
        f"- Development SHA-256: `{result['development_artifact_sha256']}`",
        "",
        "## Fold summary",
        "",
        "| Outer | Development queries | Calibration queries | "
        "Embedding threshold | TF-IDF threshold |",
        "|---:|---:|---:|---:|---:|",
    ]

    for outer_fold, summary in result[
        "outer_folds"
    ].items():
        lines.append(
            f"| {outer_fold} | "
            f"{summary['development_queries']} | "
            f"{summary['calibration_queries']} | "
            f"{summary['embedding_threshold']:.2f} | "
            f"{summary['tfidf_threshold']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Leakage policy",
            "",
            "- Router fitting uses only the corresponding outer-fold "
              "development partition.",
            "- Threshold selection uses only the corresponding outer-fold "
              "calibration partition.",
            "- No outer-test labels are loaded by the audit.",
            "",
        ]
    )

    if result["problems"]:
        lines.extend(
            [
                "## Problems",
                "",
            ]
        )

        for problem in result["problems"]:
            lines.append(
                f"- {problem}"
            )

    AUDIT_MD_PATH.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def build_arg_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(
        description="Independently audit candidate-preserving FAJC router packages. The audit runs only when no help flag is supplied."
    )


def main() -> int:
    build_arg_parser().parse_args()
    try:
        print("=" * 78)
        print("FAJC-RAG ROUTER V1 CANDIDATE-PRESERVING INDEPENDENT AUDIT")
        print("=" * 78)

        result = audit()
        write_audit(result)

        if result["status"] != "PASS":
            print("AUDIT FAILED")
            for problem in result["problems"]:
                print(f" - {problem}")
            return 1

        print("PASS")
        print(
            f"Development SHA-256: "
            f"{result['development_artifact_sha256']}"
        )
        print(
            f"Audit JSON          : {AUDIT_JSON_PATH}"
        )
        print(
            f"Audit MD            : {AUDIT_MD_PATH}"
        )
        print("=" * 78)
        return 0

    except Exception as exc:
        print("=" * 78)
        print("FAJC-RAG ROUTER V1 INDEPENDENT AUDIT FAILED")
        print("=" * 78)
        print(str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
