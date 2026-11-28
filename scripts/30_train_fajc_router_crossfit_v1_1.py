"""
Experiment 2.2 — Train candidate-preserving, windowed FAJC-RAG routers.

Purpose
-------
Train candidate-preserving FAJC three-way routers separately inside each
locked outer fold, using ONLY that outer fold's FAJC development partition.
Select the special-route confidence threshold only on that fold's calibration
partition. Version 0.1 is preserved because its 128-token right-truncation
omitted the candidate sentence in every row.

Router target:
    ANI  = Adds new information
    CON  = Contradiction
    NONE = every other MEMERAG fine-grained category

Primary representation (v1 correction):
    Keep question + candidate sentence in every encoder window. Process each
    supplied context passage in overlapping token windows. Mean-pool windows
    within each passage, then equally mean-pool the five passage vectors.
    Explicitly set max sequence length to 512 and assert no encoded input exceeds
    the pinned backbone positional limit.

Ablation:
    word TF-IDF, 1-2 grams

Classifier:
    class-weighted LogisticRegression
    C=1.0
    solver='lbfgs'
    max_iter=2000

Calibration policy
------------------
For a fitted classifier, let p_special =
max(P(ANI), P(CON)) and special_class be whichever of ANI/CON has the
larger probability.

For threshold t:
    if p_special >= t:
        route to special_class
    else:
        route to NONE

Threshold candidates are fixed at 0.34, 0.35, ..., 0.95.

The threshold is selected ONLY on the outer fold's calibration partition,
using the following deterministic lexicographic objective:
    1. maximize 3-class balanced accuracy;
    2. maximize 3-class macro F1;
    3. minimize special-route rate;
    4. maximize threshold.

No outer-test row or label is used for training, representation choice,
classifier fitting, or threshold selection.

Important implementation note
-----------------------------
The research proposal mentions a "context summary" in the router input.
The preparation artifact intentionally contains the full supplied context
serialized losslessly rather than introducing a separate LLM summarizer.
This is a documented implementation choice intended to avoid an additional
model dependency and any extra tuning surface.

Embedding model
---------------
The repository's existing all-MiniLM-L6-v2 provider is NOT used here because
the study is multilingual. The router uses the explicitly multilingual
paraphrase-multilingual-MiniLM-L12-v2 model, which is documented by
Sentence-Transformers as supporting 50 languages and producing 384-d vectors.

Outputs
-------
experiments/runs/fajc_rag/routers_v1_candidate_preserving/
    outer_fold_0/
        embedding_router.joblib
        embedding_calibration_predictions.parquet
        embedding_threshold_candidates.csv
        tfidf_router.joblib
        tfidf_calibration_predictions.parquet
        tfidf_threshold_candidates.csv
        embedding_window_audit.parquet
        embedding_representation_manifest.json
        fold_summary.json
        frozen_routing_policy.json
        ...
    ...
    fajc_router_training_manifest.json

Run
---
python scripts\\30_train_fajc_router_crossfit_v1_1.py --preflight-only
python scripts\\30_train_fajc_router_crossfit_v1_1.py
"""

from __future__ import annotations

import argparse
import json
import hashlib
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
)
from sklearn.pipeline import Pipeline


# ============================================================================
# 1. LOCKED PATHS / CONSTANTS
# ============================================================================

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

EXPERIMENT_ID = "EXP2_FAJC_ROUTER_0_2_CANDIDATE_PRESERVING"
REPRESENTATION_ID = "candidate_preserving_passage_window_mean_pool_v1"
ENCODER_MAX_SEQ_LENGTH = 512
PASSAGE_WINDOW_TOKENS = 320
PASSAGE_WINDOW_OVERLAP_TOKENS = 64
EXPECTED_CONTEXT_PASSAGES = 5

SEED = 42
N_OUTER_FOLDS = 5

EXPECTED_TOTAL_CANONICAL_ROWS = 1352
EXPECTED_DERIVED_ROWS = 5408

EXPECTED_DEVELOPMENT_QUERIES = 450
EXPECTED_CALIBRATION_QUERIES = 150

ALLOWED_ROUTER_TARGETS = ["ANI", "CON", "NONE"]

TARGET_TO_ID = {
    "ANI": 0,
    "CON": 1,
    "NONE": 2,
}

ID_TO_TARGET = {
    0: "ANI",
    1: "CON",
    2: "NONE",
}

# Frozen multilingual model choice for the primary router.
# This revision is a specific immutable Hugging Face commit observed when
# this script was prepared, rather than the moving "main" branch.
MULTILINGUAL_MODEL_NAME = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
MULTILINGUAL_MODEL_REVISION = (
    "383bbb10e05bb8885acd71a7956dc2d823b60305c"
)

EMBEDDING_DIMENSION = 384
EMBEDDING_BATCH_SIZE = 64

LOGREG_C = 1.0
LOGREG_SOLVER = "lbfgs"
LOGREG_MAX_ITER = 2000
LOGREG_CLASS_WEIGHT = "balanced"

TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_MIN_DF = 2
TFIDF_MAX_FEATURES = 100_000
TFIDF_SUBLINEAR_TF = True
TFIDF_LOWERCASE = True

THRESHOLDS = np.round(
    np.arange(0.34, 0.951, 0.01),
    2,
)

REQUIRED_COLUMNS = {
    "language",
    "query_id",
    "sentence_id",
    "query_key",
    "context_group_id",
    "outer_evaluation_fold",
    "fajc_partition",
    "query",
    "context_json",
    "sentence",
    "gold_factuality",
    "gold_fine_grained_factuality",
    "router_target",
    "router_input_text",
}


# ============================================================================
# 2. UTILITIES
# ============================================================================

def fail(message: str) -> None:
    raise RuntimeError(message)


def ensure_project_root() -> None:
    if not PROJECT_ROOT.exists():
        fail(f"Project root does not exist: {PROJECT_ROOT}")

    if Path.cwd().resolve() != PROJECT_ROOT.resolve():
        fail(
            "Run this script from the project root.\n"
            f"Expected: {PROJECT_ROOT}\n"
            f"Observed: {Path.cwd().resolve()}"
        )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def json_load(path: Path) -> Any:
    try:
        return json.loads(
            path.read_text(
                encoding="utf-8"
            )
        )
    except Exception as exc:
        fail(
            f"Could not parse JSON file {path}: {exc}"
        )


def json_dump(path: Path, obj: Any) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def float_or_fail(value: Any, field: str) -> float:
    try:
        result = float(value)
    except (
        TypeError,
        ValueError,
    ) as exc:
        fail(
            f"Non-numeric {field}: {value!r}"
        )
        raise exc

    if not np.isfinite(result):
        fail(
            f"Non-finite {field}: {value!r}"
        )

    return result


# ============================================================================
# 3. INPUT VALIDATION
# ============================================================================

def load_development_artifact() -> tuple[
    pd.DataFrame,
    dict[str, Any],
]:
    if not DEVELOPMENT_PATH.exists():
        fail(
            f"Missing FAJC development artifact: "
            f"{DEVELOPMENT_PATH}"
        )

    if not DEVELOPMENT_MANIFEST_PATH.exists():
        fail(
            f"Missing FAJC development manifest: "
            f"{DEVELOPMENT_MANIFEST_PATH}"
        )

    manifest = json_load(
        DEVELOPMENT_MANIFEST_PATH
    )

    if manifest.get("status") != "PASS":
        fail(
            "FAJC development manifest is not PASS: "
            f"{manifest.get('status')!r}"
        )

    expected_hash = manifest.get(
        "derived_artifact_sha256"
    )

    observed_hash = sha256_file(
        DEVELOPMENT_PATH
    )

    if expected_hash != observed_hash:
        fail(
            "FAJC development artifact hash mismatch.\n"
            f"Manifest: {expected_hash}\n"
            f"Observed: {observed_hash}"
        )

    frame = pd.read_parquet(
        DEVELOPMENT_PATH,
        engine="pyarrow",
    )

    if len(frame) != EXPECTED_DERIVED_ROWS:
        fail(
            f"Expected {EXPECTED_DERIVED_ROWS} derived rows; "
            f"observed {len(frame)}"
        )

    missing = sorted(
        REQUIRED_COLUMNS
        - set(frame.columns)
    )

    if missing:
        fail(
            "Development artifact is missing required columns: "
            f"{missing}"
        )

    frame = frame.copy()

    frame["language"] = (
        frame["language"]
        .astype(str)
        .str.upper()
    )
    frame["query_id"] = (
        frame["query_id"]
        .astype(str)
    )
    frame["sentence_id"] = (
        frame["sentence_id"]
        .astype(int)
    )
    frame["outer_evaluation_fold"] = (
        frame["outer_evaluation_fold"]
        .astype(int)
    )
    frame["context_group_id"] = (
        frame["context_group_id"]
        .astype(int)
    )

    if not frame["fajc_partition"].isin(
        ["development", "calibration"]
    ).all():
        fail(
            "Invalid FAJC partition values detected."
        )

    if not frame["router_target"].isin(
        ALLOWED_ROUTER_TARGETS
    ).all():
        fail(
            "Invalid router_target values detected."
        )

    if frame["query_key"].isna().any():
        fail("Missing query_key values.")

    if frame["router_input_text"].isna().any():
        fail("Missing router_input_text values.")

    # No null/empty router input.
    empty_router = (
        frame["router_input_text"]
        .astype(str)
        .str.strip()
        .eq("")
    )

    if empty_router.any():
        fail(
            "Empty router_input_text values detected."
        )

    return frame, manifest


def validate_outer_fold_views(
    frame: pd.DataFrame,
) -> None:
    """
    Confirm that for each outer evaluation fold, the supplied development
    artifact contains exactly the corresponding outer-training query set.

    This repeats the critical outer-test exclusion check immediately before
    model fitting rather than relying only on the previous preparation audit.
    """
    for outer_fold in range(N_OUTER_FOLDS):
        subset = frame[
            frame["outer_evaluation_fold"] == outer_fold
        ]

        if subset.empty:
            fail(
                f"Outer fold {outer_fold}: no method-development rows."
            )

        frozen_test_queries = set(
            frame.loc[
                frame["outer_evaluation_fold"]
                != outer_fold,
                "query_key",
            ]
            .astype(str)
            .unique()
        )

        # This comparison cannot directly identify "test" because the derived
        # artifact stores training views only. We therefore use the fact that
        # each outer-fold view has exactly 600 distinct training queries.
        query_count = (
            subset["query_key"]
            .nunique()
        )

        if query_count != 600:
            fail(
                f"Outer fold {outer_fold}: expected 600 training queries; "
                f"observed {query_count}"
            )

        partition_query_counts = (
            subset.groupby(
                "fajc_partition"
            )["query_key"]
            .nunique()
            .to_dict()
        )

        if partition_query_counts.get(
            "development"
        ) != EXPECTED_DEVELOPMENT_QUERIES:
            fail(
                f"Outer fold {outer_fold}: expected "
                f"{EXPECTED_DEVELOPMENT_QUERIES} development queries; "
                f"observed {partition_query_counts.get('development')}"
            )

        if partition_query_counts.get(
            "calibration"
        ) != EXPECTED_CALIBRATION_QUERIES:
            fail(
                f"Outer fold {outer_fold}: expected "
                f"{EXPECTED_CALIBRATION_QUERIES} calibration queries; "
                f"observed {partition_query_counts.get('calibration')}"
            )

        for query_key, partition_n in (
            subset.groupby("query_key")[
                "fajc_partition"
            ]
            .nunique()
            .items()
        ):
            if int(partition_n) != 1:
                fail(
                    f"Outer fold {outer_fold}: query {query_key} "
                    "appears in multiple FAJC partitions."
                )

        for group_id, partition_n in (
            subset.groupby("context_group_id")[
                "fajc_partition"
            ]
            .nunique()
            .items()
        ):
            if int(partition_n) != 1:
                fail(
                    f"Outer fold {outer_fold}: context group {group_id} "
                    "appears in multiple FAJC partitions."
                )

        # `frozen_test_queries` is deliberately not used for a set subtraction
        # against another view: the preparation artifact has no "test rows".
        # Instead, verify the exact four-view multiplicity globally below.

    multiplicities = (
        frame.groupby(
            [
                "language",
                "query_id",
                "sentence_id",
            ]
        )["outer_evaluation_fold"]
        .nunique()
    )

    if not (multiplicities == 4).all():
        fail(
            "Every sentence must occur in exactly four non-test outer-fold "
            "views."
        )

    duplicate = frame.duplicated(
        subset=[
            "language",
            "query_id",
            "sentence_id",
            "outer_evaluation_fold",
        ],
        keep=False,
    )

    if duplicate.any():
        fail(
            "Duplicate sentence/outer-fold rows detected."
        )


# ============================================================================
# 4. ROUTER MODEL HELPERS
# ============================================================================

def make_logistic_regression() -> LogisticRegression:
    """
    Locked classifier configuration.

    `lbfgs` supports multiclass logistic regression and is deterministic for
    this fixed configuration in the current scikit-learn implementation.
    """
    return LogisticRegression(
        C=LOGREG_C,
        solver=LOGREG_SOLVER,
        max_iter=LOGREG_MAX_ITER,
        class_weight=LOGREG_CLASS_WEIGHT,
        random_state=SEED,
    )


def encode_targets(
    target_series: pd.Series,
) -> np.ndarray:
    unknown = sorted(
        set(target_series.astype(str))
        - set(ALLOWED_ROUTER_TARGETS)
    )

    if unknown:
        fail(
            f"Unknown router targets: {unknown}"
        )

    return (
        target_series.astype(str)
        .map(TARGET_TO_ID)
        .to_numpy(dtype=np.int64)
    )


def validate_three_class_presence(
    y: np.ndarray,
    label: str,
) -> None:
    observed = set(
        np.unique(y).tolist()
    )

    expected = set(
        TARGET_TO_ID.values()
    )

    if observed != expected:
        counts = {
            target: int(
                np.sum(
                    y == TARGET_TO_ID[target]
                )
            )
            for target in ALLOWED_ROUTER_TARGETS
        }

        fail(
            f"{label}: expected all three router classes; "
            f"observed {counts}"
        )


def route_with_threshold(
    probabilities: np.ndarray,
    threshold: float,
) -> np.ndarray:
    if probabilities.ndim != 2:
        fail(
            "Classifier probabilities must be 2-D."
        )

    if probabilities.shape[1] != 3:
        fail(
            f"Expected 3 probability columns; "
            f"observed {probabilities.shape[1]}"
        )

    if threshold < 0.0 or threshold > 1.0:
        fail(
            f"Invalid threshold: {threshold}"
        )

    special_probs = probabilities[:, :2]
    special_class = np.argmax(
        special_probs,
        axis=1,
    )
    max_special = np.max(
        special_probs,
        axis=1,
    )

    predicted = np.full(
        probabilities.shape[0],
        TARGET_TO_ID["NONE"],
        dtype=np.int64,
    )

    use_special = (
        max_special >= threshold
    )

    predicted[use_special] = (
        special_class[use_special]
    )

    return predicted


def evaluate_thresholds(
    probabilities: np.ndarray,
    y_true: np.ndarray,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for threshold in THRESHOLDS:
        predicted = route_with_threshold(
            probabilities,
            float(threshold),
        )

        balanced_accuracy = (
            balanced_accuracy_score(
                y_true,
                predicted,
            )
        )

        macro_f1 = (
            f1_score(
                y_true,
                predicted,
                labels=[0, 1, 2],
                average="macro",
                zero_division=0,
            )
        )

        special_route_rate = float(
            np.mean(
                predicted != TARGET_TO_ID["NONE"]
            )
        )

        rows.append(
            {
                "threshold": float(threshold),
                "balanced_accuracy": float(
                    balanced_accuracy
                ),
                "macro_f1": float(
                    macro_f1
                ),
                "special_route_rate": special_route_rate,
            }
        )

    result = pd.DataFrame(
        rows
    )

    result = result.sort_values(
        [
            "balanced_accuracy",
            "macro_f1",
            "special_route_rate",
            "threshold",
        ],
        ascending=[
            False,
            False,
            True,
            False,
        ],
        kind="mergesort",
    ).reset_index(drop=True)

    if result.empty:
        fail("Threshold evaluation produced no rows.")

    return result


def summarize_predictions(
    probabilities: np.ndarray,
    y_true: np.ndarray,
    threshold: float,
) -> pd.DataFrame:
    predicted = route_with_threshold(
        probabilities,
        threshold,
    )

    return pd.DataFrame(
        {
            "true_target": [
                ID_TO_TARGET[int(x)]
                for x in y_true
            ],
            "p_ANI": probabilities[:, 0],
            "p_CON": probabilities[:, 1],
            "p_NONE": probabilities[:, 2],
            "max_special_probability": np.max(
                probabilities[:, :2],
                axis=1,
            ),
            "argmax_special_class": [
                ID_TO_TARGET[int(x)]
                for x in np.argmax(
                    probabilities[:, :2],
                    axis=1,
                )
            ],
            "route_prediction": [
                ID_TO_TARGET[int(x)]
                for x in predicted
            ],
            "threshold": float(threshold),
        }
    )


def load_embedding_model():
    # v0 left the SentenceTransformer wrapper at 128 despite the backbone
    # supporting 512 positions. v1 explicitly sets and validates the limit.
    try:
        import torch
    except Exception as exc:
        fail(
            "PyTorch import failed.\n"
            f"Exception type: {type(exc).__name__}\n"
            f"Exception: {exc}"
        )

    try:
        import sentence_transformers
        from sentence_transformers import SentenceTransformer
    except Exception as exc:
        fail(
            "sentence-transformers import failed.\n"
            f"Exception type: {type(exc).__name__}\n"
            f"Exception: {exc}"
        )

    print(f"      torch version            : {getattr(torch, '__version__', 'unknown')}")
    print(
        "      sentence-transformers   : "
        f"{getattr(sentence_transformers, '__version__', 'unknown')}"
    )
    try:
        torch.set_num_threads(1)
    except Exception as exc:
        fail(f"Could not set torch CPU thread count: {type(exc).__name__}: {exc}")

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    print("      Loading pinned multilingual embedding model:")
    print(f"      {MULTILINGUAL_MODEL_NAME}")
    print(f"      revision={MULTILINGUAL_MODEL_REVISION}")
    print("      device=cpu")

    try:
        model = SentenceTransformer(
            MULTILINGUAL_MODEL_NAME,
            revision=MULTILINGUAL_MODEL_REVISION,
            device="cpu",
        )
    except Exception as exc:
        fail(
            "Could not load the pinned multilingual embedding model.\n"
            f"Exception type: {type(exc).__name__}\n"
            f"Exception: {exc}\n"
            "The pinned model revision must not be removed or replaced."
        )

    module = model._first_module()
    backbone_limit = int(
        getattr(module.auto_model.config, "max_position_embeddings", 0)
    )
    if backbone_limit < ENCODER_MAX_SEQ_LENGTH:
        fail(
            "Backbone positional capacity is smaller than the v1 sequence "
            f"length: capacity={backbone_limit}, requested={ENCODER_MAX_SEQ_LENGTH}."
        )

    model.max_seq_length = ENCODER_MAX_SEQ_LENGTH
    if int(model.max_seq_length) != ENCODER_MAX_SEQ_LENGTH:
        fail(
            f"Could not configure model.max_seq_length={ENCODER_MAX_SEQ_LENGTH}; "
            f"observed {model.max_seq_length}."
        )

    # Do not permanently raise tokenizer.model_max_length here. In the installed
    # Sentence Transformers version, model.max_seq_length reflects the wrapped
    # tokenizer's max length, so leaving this at 1,000,000 silently disables the
    # intended 512-token contract. Long source passages are measured with the
    # temporary helper below, which restores the configured 512-token limit
    # before any embedding call.

    dimension = model.get_sentence_embedding_dimension()
    if int(dimension) != EMBEDDING_DIMENSION:
        fail(
            "Multilingual embedding dimension mismatch: "
            f"expected {EMBEDDING_DIMENSION}, observed {dimension}"
        )

    print(f"      backbone positional limit: {backbone_limit}")
    print(f"      configured sequence limit: {model.max_seq_length}")
    print(f"      embedding dimension       : {dimension}")
    return model


def parse_router_context(context_json: Any, row_label: str) -> list[str]:
    if not isinstance(context_json, str):
        fail(f"context_json must be a string for {row_label}.")
    try:
        raw_context = json.loads(context_json)
    except json.JSONDecodeError as exc:
        fail(f"Invalid context_json for {row_label}: {exc}")
    if not isinstance(raw_context, list) or len(raw_context) != EXPECTED_CONTEXT_PASSAGES:
        fail(
            f"{row_label}: expected exactly {EXPECTED_CONTEXT_PASSAGES} supplied "
            f"passages; observed "
            f"{len(raw_context) if isinstance(raw_context, list) else type(raw_context).__name__}."
        )

    passages: list[str] = []
    for passage_index, entry in enumerate(raw_context):
        if not isinstance(entry, dict) or set(entry.keys()) != {"text"}:
            fail(f"{row_label}: unexpected context schema at passage {passage_index}.")
        value = entry["text"]
        if not isinstance(value, str) or not value.strip():
            fail(f"{row_label}: empty or invalid passage {passage_index}.")
        passages.append(value.strip())
    return passages


def build_candidate_prefix(
    question: str,
    candidate_sentence: str,
) -> tuple[str, int, int]:
    question = question.strip()
    candidate_sentence = candidate_sentence.strip()
    if not question:
        fail("Router question is empty.")
    if not candidate_sentence:
        fail("Candidate answer sentence is empty.")

    label = "QUESTION\n" + question + "\n\nCANDIDATE ANSWER SENTENCE\n"
    prefix = label + candidate_sentence + "\n\n"
    return prefix, len(label), len(label) + len(candidate_sentence)


def valid_content_offsets(offset_mapping: Any) -> list[tuple[int, int]]:
    return [
        (int(start), int(end))
        for start, end in offset_mapping
        if int(end) > int(start)
    ]


def tokenize_without_truncation(
    tokenizer: Any,
    text: str,
    **kwargs: Any,
) -> Any:
    """Tokenize long source text for window planning without changing model limits.

    The tokenizer warns when an untruncated text exceeds model_max_length. We
    temporarily raise that warning/validation limit for this tokenizer call only,
    then restore it in a finally block. The SentenceTransformer wrapper's active
    max_seq_length is therefore back at 512 before any model.encode call.
    """
    if kwargs.get("truncation", False) is not False:
        fail("tokenize_without_truncation only accepts truncation=False.")
    kwargs["truncation"] = False
    original_max_length = tokenizer.model_max_length
    try:
        tokenizer.model_max_length = 1_000_000
        return tokenizer(text, **kwargs)
    finally:
        tokenizer.model_max_length = original_max_length


def build_passage_windows_for_row(
    *,
    row: Any,
    row_position: int,
    outer_fold: int,
    partition: str,
    tokenizer: Any,
) -> tuple[list[str], list[dict[str, Any]], list[list[int]], dict[str, Any]]:
    """Create lossless overlapping context windows with candidate-first inputs."""
    row_label = (
        f"fold={outer_fold}, partition={partition}, "
        f"query_key={row.query_key}, sentence_id={row.sentence_id}"
    )
    candidate = str(row.sentence).strip()
    prefix, candidate_start, candidate_end = build_candidate_prefix(
        str(row.query), candidate
    )
    passages = parse_router_context(row.context_json, row_label)

    metadata = {
        "outer_evaluation_fold": int(outer_fold),
        "fajc_partition": str(partition),
        "language": str(row.language).upper(),
        "query_id": str(row.query_id),
        "sentence_id": int(row.sentence_id),
        "query_key": str(row.query_key),
        "row_position": int(row_position),
    }

    all_texts: list[str] = []
    window_records: list[dict[str, Any]] = []
    passage_window_positions: list[list[int]] = []
    candidate_token_counts: list[int] = []
    max_encoded_tokens = 0
    window_counts: list[int] = []

    for passage_index, passage_text in enumerate(passages):
        passage_tokens = tokenize_without_truncation(
            tokenizer,
            passage_text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        offsets = valid_content_offsets(passage_tokens["offset_mapping"])
        token_count = len(offsets)
        if token_count == 0:
            fail(f"{row_label}: passage {passage_index} has no content tokens.")

        coverage = np.zeros(token_count, dtype=np.int32)
        row_passage_positions: list[int] = []
        start_token = 0
        window_index = 0

        while start_token < token_count:
            end_token = min(start_token + PASSAGE_WINDOW_TOKENS, token_count)
            accepted = None

            while end_token > start_token:
                char_start = offsets[start_token][0]
                char_end = offsets[end_token - 1][1]
                passage_chunk = passage_text[char_start:char_end]
                if not passage_chunk:
                    end_token -= 1
                    continue

                header = (
                    f"CONTEXT PASSAGE {passage_index + 1}/{len(passages)} "
                    f"WINDOW TOKENS {start_token}:{end_token}\n"
                )
                input_text = prefix + header + passage_chunk
                full_encoding = tokenize_without_truncation(
                    tokenizer,
                    input_text,
                    add_special_tokens=True,
                    return_offsets_mapping=True,
                )
                encoded_input_tokens = len(full_encoding["input_ids"])
                input_offsets = valid_content_offsets(full_encoding["offset_mapping"])
                candidate_token_count = sum(
                    1 for token_start, token_end in input_offsets
                    if token_end > candidate_start and token_start < candidate_end
                )

                if encoded_input_tokens <= ENCODER_MAX_SEQ_LENGTH:
                    if candidate_token_count <= 0:
                        fail(
                            f"{row_label}: candidate not tokenized in passage "
                            f"{passage_index}, window {window_index}."
                        )
                    accepted = (
                        input_text,
                        char_start,
                        char_end,
                        encoded_input_tokens,
                        candidate_token_count,
                        end_token,
                    )
                    break

                # Reduce oversized windows deterministically; never silently truncate.
                excess = encoded_input_tokens - ENCODER_MAX_SEQ_LENGTH
                decrement = max(1, min(excess + 8, end_token - start_token))
                end_token -= decrement

            if accepted is None:
                fail(
                    f"{row_label}: unable to fit a context token within "
                    f"{ENCODER_MAX_SEQ_LENGTH} positions while preserving candidate."
                )

            (
                input_text,
                char_start,
                char_end,
                encoded_input_tokens,
                candidate_token_count,
                accepted_end_token,
            ) = accepted

            coverage[start_token:accepted_end_token] += 1
            global_window_position = len(all_texts)
            all_texts.append(input_text)
            row_passage_positions.append(global_window_position)
            max_encoded_tokens = max(max_encoded_tokens, encoded_input_tokens)
            candidate_token_counts.append(candidate_token_count)

            window_records.append({
                **metadata,
                "passage_index": int(passage_index),
                "window_index": int(window_index),
                "passage_token_count": int(token_count),
                "window_start_token": int(start_token),
                "window_end_token": int(accepted_end_token),
                "window_token_count": int(accepted_end_token - start_token),
                "context_char_start": int(char_start),
                "context_char_end": int(char_end),
                "encoded_input_tokens": int(encoded_input_tokens),
                "candidate_token_count": int(candidate_token_count),
                "max_seq_length": int(ENCODER_MAX_SEQ_LENGTH),
                "input_text_sha256": hashlib.sha256(
                    input_text.encode("utf-8")
                ).hexdigest(),
            })

            if accepted_end_token >= token_count:
                break
            next_start = accepted_end_token - PASSAGE_WINDOW_OVERLAP_TOKENS
            if next_start <= start_token:
                next_start = start_token + 1
            start_token = next_start
            window_index += 1

        if np.any(coverage <= 0):
            uncovered = np.flatnonzero(coverage <= 0)
            fail(
                f"{row_label}: uncovered content tokens in passage {passage_index}; "
                f"first indices={uncovered[:10].tolist()}."
            )
        if not row_passage_positions:
            fail(f"{row_label}: no windows generated for passage {passage_index}.")

        passage_window_positions.append(row_passage_positions)
        window_counts.append(len(row_passage_positions))

    row_summary = {
        **metadata,
        "n_passages": int(len(passages)),
        "n_windows": int(len(all_texts)),
        "max_encoded_input_tokens": int(max_encoded_tokens),
        "min_candidate_tokens_per_window": int(min(candidate_token_counts)),
        "max_candidate_tokens_per_window": int(max(candidate_token_counts)),
        "all_candidate_visible": True,
        "all_context_tokens_covered": True,
        "max_windows_in_any_passage": int(max(window_counts)),
    }
    return all_texts, window_records, passage_window_positions, row_summary


def encode_candidate_preserving_rows(
    model: Any,
    rows: pd.DataFrame,
    *,
    outer_fold: int,
    partition: str,
) -> tuple[np.ndarray, pd.DataFrame, dict[str, Any]]:
    """Embed windows, then mean-pool within passage and equally across passages."""
    if rows.empty:
        fail(f"Empty {partition} partition for outer fold {outer_fold}.")
    if int(model.max_seq_length) != ENCODER_MAX_SEQ_LENGTH:
        fail(
            f"Expected model max_seq_length={ENCODER_MAX_SEQ_LENGTH}; "
            f"observed {model.max_seq_length}."
        )

    tokenizer = model._first_module().tokenizer
    all_texts: list[str] = []
    all_window_records: list[dict[str, Any]] = []
    row_to_passage_window_positions: list[list[list[int]]] = []
    row_summaries: list[dict[str, Any]] = []

    for row_position, row in enumerate(rows.reset_index(drop=True).itertuples(index=False)):
        row_texts, row_records, row_passage_positions, row_summary = (
            build_passage_windows_for_row(
                row=row,
                row_position=row_position,
                outer_fold=outer_fold,
                partition=partition,
                tokenizer=tokenizer,
            )
        )
        global_offset = len(all_texts)
        all_texts.extend(row_texts)
        for local_index, record in enumerate(row_records):
            record["window_batch_position"] = int(global_offset + local_index)
        row_to_passage_window_positions.append([
            [global_offset + local_index for local_index in positions]
            for positions in row_passage_positions
        ])
        all_window_records.extend(row_records)
        row_summaries.append(row_summary)

    window_embeddings = encode_embedding(model, all_texts)
    if window_embeddings.shape != (len(all_texts), EMBEDDING_DIMENSION):
        fail(
            f"Unexpected window embedding shape {window_embeddings.shape}; "
            f"expected {(len(all_texts), EMBEDDING_DIMENSION)}."
        )

    pooled_rows = np.zeros((len(rows), EMBEDDING_DIMENSION), dtype=np.float32)
    for row_position, per_passage_positions in enumerate(row_to_passage_window_positions):
        passage_vectors: list[np.ndarray] = []
        for positions in per_passage_positions:
            vectors = window_embeddings[np.asarray(positions, dtype=np.int64)]
            passage_vector = vectors.mean(axis=0)
            norm = float(np.linalg.norm(passage_vector))
            if not np.isfinite(norm) or norm <= 1e-12:
                fail(f"Invalid pooled passage vector at row {row_position}.")
            passage_vectors.append((passage_vector / norm).astype(np.float32))

        if len(passage_vectors) != EXPECTED_CONTEXT_PASSAGES:
            fail(
                f"Row {row_position}: expected {EXPECTED_CONTEXT_PASSAGES} passages; "
                f"observed {len(passage_vectors)}."
            )
        row_vector = np.mean(np.stack(passage_vectors, axis=0), axis=0)
        norm = float(np.linalg.norm(row_vector))
        if not np.isfinite(norm) or norm <= 1e-12:
            fail(f"Invalid pooled row vector at row {row_position}.")
        pooled_rows[row_position] = (row_vector / norm).astype(np.float32)

    window_audit = pd.DataFrame(all_window_records)
    if len(window_audit) != len(all_texts):
        fail("Window audit count differs from embedded window count.")
    if not (window_audit["encoded_input_tokens"] <= ENCODER_MAX_SEQ_LENGTH).all():
        fail("At least one encoded window exceeds max_seq_length.")
    if not window_audit["candidate_token_count"].gt(0).all():
        fail("At least one window lacks candidate tokens.")
    if not np.isfinite(pooled_rows).all():
        fail("Non-finite candidate-preserving row embeddings.")

    stats = {
        "source_rows": int(len(rows)),
        "context_passages": int(len(rows) * EXPECTED_CONTEXT_PASSAGES),
        "encoded_windows": int(len(all_texts)),
        "mean_windows_per_passage": float(
            window_audit.groupby([
                "language", "query_id", "sentence_id",
                "fajc_partition", "passage_index"
            ]).size().mean()
        ),
        "max_encoded_input_tokens": int(window_audit["encoded_input_tokens"].max()),
        "candidate_complete_window_rate": 1.0,
        "all_passage_content_tokens_covered": True,
        "embedding_dimension": int(pooled_rows.shape[1]),
    }
    return pooled_rows, window_audit, stats


def encode_embedding(
    model: Any,
    texts: list[str],
) -> np.ndarray:
    if not texts:
        fail("Cannot embed an empty text list.")
    if int(model.max_seq_length) != ENCODER_MAX_SEQ_LENGTH:
        fail(
            "Refusing to encode with an unexpected sequence limit: "
            f"expected {ENCODER_MAX_SEQ_LENGTH}, observed {model.max_seq_length}."
        )

    embeddings = model.encode(
        texts,
        batch_size=EMBEDDING_BATCH_SIZE,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    array = np.asarray(
        embeddings,
        dtype=np.float32,
    )

    if array.ndim != 2:
        fail(
            f"Expected 2-D embeddings; observed shape {array.shape}"
        )

    if array.shape[0] != len(texts):
        fail(
            "Embedding row count mismatch: "
            f"expected {len(texts)}, observed {array.shape[0]}"
        )

    if array.shape[1] != EMBEDDING_DIMENSION:
        fail(
            "Embedding dimension mismatch: "
            f"expected {EMBEDDING_DIMENSION}, observed {array.shape[1]}"
        )

    if not np.isfinite(array).all():
        fail("Non-finite embedding values detected.")

    return array


def make_tfidf_pipeline() -> Pipeline:
    vectorizer = TfidfVectorizer(
        lowercase=TFIDF_LOWERCASE,
        ngram_range=TFIDF_NGRAM_RANGE,
        min_df=TFIDF_MIN_DF,
        max_features=TFIDF_MAX_FEATURES,
        sublinear_tf=TFIDF_SUBLINEAR_TF,
        dtype=np.float32,
    )

    return Pipeline(
        [
            (
                "tfidf",
                vectorizer,
            ),
            (
                "classifier",
                make_logistic_regression(),
            ),
        ]
    )


def save_embeddings(
    path: Path,
    array: np.ndarray,
) -> str:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.save(
        path,
        array,
        allow_pickle=False,
    )

    return sha256_file(path)


# ============================================================================
# 5. TRAIN ONE OUTER FOLD
# ============================================================================

def train_one_outer_fold(
    frame: pd.DataFrame,
    outer_fold: int,
    embedding_model: Any,
) -> dict[str, Any]:
    fold_root = (
        ROUTER_ROOT
        / f"outer_fold_{outer_fold}"
    )

    fold_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    subset = frame[
        frame["outer_evaluation_fold"]
        == outer_fold
    ].copy()

    development = subset[
        subset["fajc_partition"]
        == "development"
    ].copy()

    calibration = subset[
        subset["fajc_partition"]
        == "calibration"
    ].copy()

    if (
        development["query_key"].nunique()
        != EXPECTED_DEVELOPMENT_QUERIES
    ):
        fail(
            f"Outer fold {outer_fold}: unexpected development query count."
        )

    if (
        calibration["query_key"].nunique()
        != EXPECTED_CALIBRATION_QUERIES
    ):
        fail(
            f"Outer fold {outer_fold}: unexpected calibration query count."
        )

    y_dev = encode_targets(
        development["router_target"]
    )
    y_cal = encode_targets(
        calibration["router_target"]
    )

    validate_three_class_presence(
        y_dev,
        f"Outer {outer_fold} development",
    )

    validate_three_class_presence(
        y_cal,
        f"Outer {outer_fold} calibration",
    )

    development_texts = (
        development["router_input_text"]
        .astype(str)
        .tolist()
    )
    calibration_texts = (
        calibration["router_input_text"]
        .astype(str)
        .tolist()
    )

    # ------------------------------------------------------------------
    # Primary multilingual embedding router
    # ------------------------------------------------------------------
    print(
        f"      Outer {outer_fold}: encoding candidate-preserving development "
        f"({len(development_texts)} rows)..."
    )

    dev_embeddings, dev_window_audit, dev_embedding_stats = (
        encode_candidate_preserving_rows(
            embedding_model,
            development,
            outer_fold=outer_fold,
            partition="development",
        )
    )

    print(
        f"      Outer {outer_fold}: encoding candidate-preserving calibration "
        f"({len(calibration_texts)} rows)..."
    )

    cal_embeddings, cal_window_audit, cal_embedding_stats = (
        encode_candidate_preserving_rows(
            embedding_model,
            calibration,
            outer_fold=outer_fold,
            partition="calibration",
        )
    )

    fold_window_audit = pd.concat(
        [dev_window_audit, cal_window_audit],
        ignore_index=True,
    )
    window_audit_path = fold_root / "embedding_window_audit.parquet"
    fold_window_audit.to_parquet(
        window_audit_path,
        engine="pyarrow",
        index=False,
    )
    window_audit_sha256 = sha256_file(window_audit_path)

    representation_manifest = {
        "experiment_id": EXPERIMENT_ID,
        "outer_fold": int(outer_fold),
        "representation": REPRESENTATION_ID,
        "model_name": MULTILINGUAL_MODEL_NAME,
        "model_revision": MULTILINGUAL_MODEL_REVISION,
        "embedding_dimension": EMBEDDING_DIMENSION,
        "embedding_max_seq_length": ENCODER_MAX_SEQ_LENGTH,
        "backbone_max_position_embeddings": int(
            embedding_model._first_module().auto_model.config.max_position_embeddings
        ),
        "passage_window_tokens": PASSAGE_WINDOW_TOKENS,
        "passage_window_overlap_tokens": PASSAGE_WINDOW_OVERLAP_TOKENS,
        "context_passages_per_candidate": EXPECTED_CONTEXT_PASSAGES,
        "pooling": "mean windows within each passage; equal-weight mean across passages; L2-normalize at each stage",
        "candidate_first_in_every_window": True,
        "all_context_tokens_covered": True,
        "development": dev_embedding_stats,
        "calibration": cal_embedding_stats,
        "window_audit_path": str(window_audit_path),
        "window_audit_sha256": window_audit_sha256,
        "window_audit_rows": int(len(fold_window_audit)),
        "outer_test_used": False,
    }
    json_dump(
        fold_root / "embedding_representation_manifest.json",
        representation_manifest,
    )

    embedding_dev_path = (
        fold_root
        / "embedding_development_embeddings.npy"
    )
    embedding_cal_path = (
        fold_root
        / "embedding_calibration_embeddings.npy"
    )

    embedding_dev_hash = save_embeddings(
        embedding_dev_path,
        dev_embeddings,
    )
    embedding_cal_hash = save_embeddings(
        embedding_cal_path,
        cal_embeddings,
    )

    embedding_classifier = make_logistic_regression()

    embedding_classifier.fit(
        dev_embeddings,
        y_dev,
    )

    embedding_cal_probabilities = (
        embedding_classifier.predict_proba(
            cal_embeddings
        )
    )

    embedding_candidates = evaluate_thresholds(
        embedding_cal_probabilities,
        y_cal,
    )

    embedding_selected = embedding_candidates.iloc[0]

    embedding_threshold = float(
        embedding_selected["threshold"]
    )

    embedding_calibration_predictions = (
        summarize_predictions(
            embedding_cal_probabilities,
            y_cal,
            embedding_threshold,
        )
    )

    embedding_model_path = (
        fold_root
        / "embedding_router.joblib"
    )

    joblib.dump(
        {
            "experiment_id": EXPERIMENT_ID,
            "outer_fold": outer_fold,
            "representation": REPRESENTATION_ID,
            "embedding_model_name": MULTILINGUAL_MODEL_NAME,
            "embedding_model_revision": MULTILINGUAL_MODEL_REVISION,
            "embedding_dimension": EMBEDDING_DIMENSION,
            "embedding_max_seq_length": ENCODER_MAX_SEQ_LENGTH,
            "passage_window_tokens": PASSAGE_WINDOW_TOKENS,
            "passage_window_overlap_tokens": PASSAGE_WINDOW_OVERLAP_TOKENS,
            "context_passages_per_candidate": EXPECTED_CONTEXT_PASSAGES,
            "pooling": "mean windows within each passage; equal-weight mean across passages; L2-normalize at each stage",
            "classifier": embedding_classifier,
            "classifier_config": {
                "C": LOGREG_C,
                "solver": LOGREG_SOLVER,
                "max_iter": LOGREG_MAX_ITER,
                "class_weight": LOGREG_CLASS_WEIGHT,
                "random_state": SEED,
            },
            "threshold": embedding_threshold,
            "threshold_candidates": [
                float(x)
                for x in THRESHOLDS
            ],
            "threshold_selection": (
                "maximize 3-class balanced accuracy; "
                "then macro-F1; then minimize special-route rate; "
                "then choose highest threshold"
            ),
        },
        embedding_model_path,
    )

    embedding_candidates_path = (
        fold_root
        / "embedding_threshold_candidates.csv"
    )
    embedding_candidates.to_csv(
        embedding_candidates_path,
        index=False,
    )

    embedding_predictions_path = (
        fold_root
        / "embedding_calibration_predictions.parquet"
    )
    embedding_calibration_predictions[
        [
            "true_target",
            "p_ANI",
            "p_CON",
            "p_NONE",
            "max_special_probability",
            "argmax_special_class",
            "route_prediction",
            "threshold",
        ]
    ].to_parquet(
        embedding_predictions_path,
        engine="pyarrow",
        index=False,
    )

    # ------------------------------------------------------------------
    # TF-IDF ablation
    # ------------------------------------------------------------------
    print(
        f"      Outer {outer_fold}: fitting TF-IDF router..."
    )

    tfidf_pipeline = make_tfidf_pipeline()

    tfidf_pipeline.fit(
        development_texts,
        y_dev,
    )

    tfidf_cal_probabilities = (
        tfidf_pipeline.predict_proba(
            calibration_texts
        )
    )

    tfidf_candidates = evaluate_thresholds(
        tfidf_cal_probabilities,
        y_cal,
    )

    tfidf_selected = tfidf_candidates.iloc[0]

    tfidf_threshold = float(
        tfidf_selected["threshold"]
    )

    tfidf_calibration_predictions = (
        summarize_predictions(
            tfidf_cal_probabilities,
            y_cal,
            tfidf_threshold,
        )
    )

    tfidf_model_path = (
        fold_root
        / "tfidf_router.joblib"
    )

    joblib.dump(
        {
            "experiment_id": EXPERIMENT_ID,
            "outer_fold": outer_fold,
            "representation": "word_tfidf",
            "tfidf_config": {
                "lowercase": TFIDF_LOWERCASE,
                "ngram_range": TFIDF_NGRAM_RANGE,
                "min_df": TFIDF_MIN_DF,
                "max_features": TFIDF_MAX_FEATURES,
                "sublinear_tf": TFIDF_SUBLINEAR_TF,
                "dtype": "float32",
            },
            "classifier_config": {
                "C": LOGREG_C,
                "solver": LOGREG_SOLVER,
                "max_iter": LOGREG_MAX_ITER,
                "class_weight": LOGREG_CLASS_WEIGHT,
                "random_state": SEED,
            },
            "pipeline": tfidf_pipeline,
            "threshold": tfidf_threshold,
            "threshold_candidates": [
                float(x)
                for x in THRESHOLDS
            ],
            "threshold_selection": (
                "maximize 3-class balanced accuracy; "
                "then macro-F1; then minimize special-route rate; "
                "then choose highest threshold"
            ),
        },
        tfidf_model_path,
    )

    tfidf_candidates_path = (
        fold_root
        / "tfidf_threshold_candidates.csv"
    )
    tfidf_candidates.to_csv(
        tfidf_candidates_path,
        index=False,
    )

    tfidf_predictions_path = (
        fold_root
        / "tfidf_calibration_predictions.parquet"
    )
    tfidf_calibration_predictions[
        [
            "true_target",
            "p_ANI",
            "p_CON",
            "p_NONE",
            "max_special_probability",
            "argmax_special_class",
            "route_prediction",
            "threshold",
        ]
    ].to_parquet(
        tfidf_predictions_path,
        engine="pyarrow",
        index=False,
    )

    # ------------------------------------------------------------------
    # Development-fit diagnostics
    # ------------------------------------------------------------------
    embedding_dev_probabilities = (
        embedding_classifier.predict_proba(
            dev_embeddings
        )
    )
    embedding_dev_predictions = route_with_threshold(
        embedding_dev_probabilities,
        embedding_threshold,
    )

    tfidf_dev_probabilities = (
        tfidf_pipeline.predict_proba(
            development_texts
        )
    )
    tfidf_dev_predictions = route_with_threshold(
        tfidf_dev_probabilities,
        tfidf_threshold,
    )

    fold_summary = {
        "outer_fold": outer_fold,
        "development_queries": int(
            development["query_key"].nunique()
        ),
        "development_sentence_rows": int(
            len(development)
        ),
        "calibration_queries": int(
            calibration["query_key"].nunique()
        ),
        "calibration_sentence_rows": int(
            len(calibration)
        ),
        "development_router_target_counts": {
            target: int(
                np.sum(
                    y_dev
                    == TARGET_TO_ID[target]
                )
            )
            for target in ALLOWED_ROUTER_TARGETS
        },
        "calibration_router_target_counts": {
            target: int(
                np.sum(
                    y_cal
                    == TARGET_TO_ID[target]
                )
            )
            for target in ALLOWED_ROUTER_TARGETS
        },
        "primary_embedding": {
            "representation": REPRESENTATION_ID,
            "embedding_max_seq_length": ENCODER_MAX_SEQ_LENGTH,
            "passage_window_tokens": PASSAGE_WINDOW_TOKENS,
            "passage_window_overlap_tokens": PASSAGE_WINDOW_OVERLAP_TOKENS,
            "context_passages_per_candidate": EXPECTED_CONTEXT_PASSAGES,
            "development_window_stats": dev_embedding_stats,
            "calibration_window_stats": cal_embedding_stats,
            "window_audit_sha256": window_audit_sha256,
            "window_audit_rows": int(len(fold_window_audit)),
            "model_name": MULTILINGUAL_MODEL_NAME,
            "model_revision": MULTILINGUAL_MODEL_REVISION,
            "embedding_dimension": EMBEDDING_DIMENSION,
            "classifier_C": LOGREG_C,
            "classifier_solver": LOGREG_SOLVER,
            "classifier_max_iter": LOGREG_MAX_ITER,
            "class_weight": LOGREG_CLASS_WEIGHT,
            "selected_threshold": embedding_threshold,
            "calibration_balanced_accuracy": float(
                embedding_selected[
                    "balanced_accuracy"
                ]
            ),
            "calibration_macro_f1": float(
                embedding_selected[
                    "macro_f1"
                ]
            ),
            "calibration_special_route_rate": float(
                embedding_selected[
                    "special_route_rate"
                ]
            ),
            "development_fit_balanced_accuracy": float(
                balanced_accuracy_score(
                    y_dev,
                    embedding_dev_predictions,
                )
            ),
            "development_fit_macro_f1": float(
                f1_score(
                    y_dev,
                    embedding_dev_predictions,
                    labels=[0, 1, 2],
                    average="macro",
                    zero_division=0,
                )
            ),
            "development_embeddings_sha256": embedding_dev_hash,
            "calibration_embeddings_sha256": embedding_cal_hash,
        },
        "tfidf_ablation": {
            "selected_threshold": tfidf_threshold,
            "calibration_balanced_accuracy": float(
                tfidf_selected[
                    "balanced_accuracy"
                ]
            ),
            "calibration_macro_f1": float(
                tfidf_selected[
                    "macro_f1"
                ]
            ),
            "calibration_special_route_rate": float(
                tfidf_selected[
                    "special_route_rate"
                ]
            ),
            "development_fit_balanced_accuracy": float(
                balanced_accuracy_score(
                    y_dev,
                    tfidf_dev_predictions,
                )
            ),
            "development_fit_macro_f1": float(
                f1_score(
                    y_dev,
                    tfidf_dev_predictions,
                    labels=[0, 1, 2],
                    average="macro",
                    zero_division=0,
                )
            ),
        },
    }

    json_dump(
        fold_root
        / "fold_summary.json",
        fold_summary,
    )

    # Exact selected-model metadata for downstream live execution.
    json_dump(
        fold_root
        / "frozen_routing_policy.json",
        {
            "experiment_id": EXPERIMENT_ID,
            "outer_fold": outer_fold,
            "primary_representation": REPRESENTATION_ID,
            "embedding_max_seq_length": ENCODER_MAX_SEQ_LENGTH,
            "passage_window_tokens": PASSAGE_WINDOW_TOKENS,
            "passage_window_overlap_tokens": PASSAGE_WINDOW_OVERLAP_TOKENS,
            "context_passages_per_candidate": EXPECTED_CONTEXT_PASSAGES,
            "pooling": "mean windows within each passage; equal-weight mean across passages; L2-normalize at each stage",
            "primary_model_artifact": str(
                embedding_model_path
            ),
            "primary_threshold": embedding_threshold,
            "ablation_representation": "word_tfidf",
            "ablation_model_artifact": str(
                tfidf_model_path
            ),
            "ablation_threshold": tfidf_threshold,
            "calibration_only_selection": True,
            "outer_test_used": False,
        },
    )

    return fold_summary


# ============================================================================
# 6. MAIN
# ============================================================================

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train v1 FAJC routers with candidate-preserving context windows. "
            "Run --preflight-only before full training."
        )
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Validate the development artifact and encode a small sample from each fold/partition; write no router artifacts and train no classifiers.",
    )
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    try:
        ensure_project_root()

        print("=" * 78)
        print("FAJC-RAG ROUTER V1 CANDIDATE-PRESERVING TRAINING / CROSS-FOLD FREEZE")
        print("=" * 78)
        print(f"Project root      : {PROJECT_ROOT}")
        print(f"Development input : {DEVELOPMENT_PATH}")
        print(f"Seed              : {SEED}")
        print(
            f"Threshold grid    : {THRESHOLDS[0]:.2f}..{THRESHOLDS[-1]:.2f}"
        )
        print(
            "Primary embedding  : "
            f"{MULTILINGUAL_MODEL_NAME}"
        )
        print(
            "Model revision     : "
            f"{MULTILINGUAL_MODEL_REVISION}"
        )
        print("Judge API calls    : NONE")
        print()

        frame, development_manifest = (
            load_development_artifact()
        )

        print("[1/4] Validating FAJC development artifact...")
        validate_outer_fold_views(
            frame
        )
        print(
            "      PASS — 5408 method-development rows; "
            "five outer-fold views valid"
        )

        if args.preflight_only:
            print("\n[Preflight] Checking candidate visibility and context coverage...")
            embedding_model = load_embedding_model()
            checks = 0
            for outer_fold in range(N_OUTER_FOLDS):
                subset = frame[frame["outer_evaluation_fold"] == outer_fold]
                for partition in ["development", "calibration"]:
                    sample = subset[subset["fajc_partition"] == partition].head(2)
                    if sample.empty:
                        fail(f"Preflight: empty fold={outer_fold}, partition={partition}.")
                    vectors, window_audit, stats = encode_candidate_preserving_rows(
                        embedding_model,
                        sample,
                        outer_fold=outer_fold,
                        partition=partition,
                    )
                    if vectors.shape != (len(sample), EMBEDDING_DIMENSION):
                        fail(
                            f"Preflight embedding shape invalid for fold={outer_fold}, "
                            f"partition={partition}."
                        )
                    if not np.isfinite(vectors).all():
                        fail(
                            f"Preflight produced non-finite vectors for fold={outer_fold}, "
                            f"partition={partition}."
                        )
                    if int(window_audit["encoded_input_tokens"].max()) > ENCODER_MAX_SEQ_LENGTH:
                        fail(
                            f"Preflight sequence limit violated for fold={outer_fold}, "
                            f"partition={partition}."
                        )
                    print(
                        f"      PASS fold={outer_fold} {partition}: "
                        f"{stats['source_rows']} rows, {stats['encoded_windows']} windows, "
                        f"max input={stats['max_encoded_input_tokens']} tokens; "
                        "candidate visible and context covered"
                    )
                    checks += 1
            print(
                f"\nPREFLIGHT PASS — {checks} fold/partition samples; "
                "no router artifacts written; no classifiers trained."
            )
            return 0

        if ROUTER_ROOT.exists() and any(ROUTER_ROOT.iterdir()):
            fail(
                f"Refusing to overwrite non-empty v1 output directory: {ROUTER_ROOT}. "
                "Archive/remove an incomplete v1 directory intentionally before restarting."
            )
        ROUTER_ROOT.mkdir(parents=True, exist_ok=True)

        embedding_model = load_embedding_model()

        print()
        print("[2/4] Training/fitting routers...")

        fold_summaries: list[dict[str, Any]] = []

        for outer_fold in range(N_OUTER_FOLDS):
            print()
            print(
                f"      ===== OUTER FOLD {outer_fold} ====="
            )

            summary = train_one_outer_fold(
                frame,
                outer_fold,
                embedding_model,
            )

            fold_summaries.append(
                summary
            )

            print(
                "      "
                f"Embedding threshold={summary['primary_embedding']['selected_threshold']:.2f}, "
                f"cal BA={summary['primary_embedding']['calibration_balanced_accuracy']:.4f}, "
                f"cal MacroF1={summary['primary_embedding']['calibration_macro_f1']:.4f}"
            )

            print(
                "      "
                f"TF-IDF threshold={summary['tfidf_ablation']['selected_threshold']:.2f}, "
                f"cal BA={summary['tfidf_ablation']['calibration_balanced_accuracy']:.4f}, "
                f"cal MacroF1={summary['tfidf_ablation']['calibration_macro_f1']:.4f}"
            )

        print()
        print("[3/4] Writing combined training manifest...")

        combined = {
            "experiment_id": EXPERIMENT_ID,
            "status": "PASS",
            "timestamp_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "seed": SEED,
            "development_artifact_path": str(
                DEVELOPMENT_PATH
            ),
            "development_artifact_sha256": sha256_file(
                DEVELOPMENT_PATH
            ),
            "development_manifest_path": str(
                DEVELOPMENT_MANIFEST_PATH
            ),
            "development_manifest_sha256": sha256_file(
                DEVELOPMENT_MANIFEST_PATH
            ),
            "model_environment": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "sklearn": sklearn.__version__,
                "numpy": np.__version__,
                "joblib": joblib.__version__,
                "torch": __import__("torch").__version__,
                "sentence_transformers": __import__(
                    "sentence_transformers"
                ).__version__,
            },
            "primary_router": {
                "representation": REPRESENTATION_ID,
                "model_name": MULTILINGUAL_MODEL_NAME,
                "model_revision": MULTILINGUAL_MODEL_REVISION,
                "embedding_dimension": EMBEDDING_DIMENSION,
                "embedding_max_seq_length": ENCODER_MAX_SEQ_LENGTH,
                "backbone_max_position_embeddings": int(
                    embedding_model._first_module().auto_model.config.max_position_embeddings
                ),
                "passage_window_tokens": PASSAGE_WINDOW_TOKENS,
                "passage_window_overlap_tokens": PASSAGE_WINDOW_OVERLAP_TOKENS,
                "context_passages_per_candidate": EXPECTED_CONTEXT_PASSAGES,
                "pooling": "mean windows within each passage; equal-weight mean across passages; L2-normalize at each stage",
                "device": "cpu",
                "batch_size": EMBEDDING_BATCH_SIZE,
            },
            "classifier": {
                "type": "LogisticRegression",
                "C": LOGREG_C,
                "solver": LOGREG_SOLVER,
                "max_iter": LOGREG_MAX_ITER,
                "class_weight": LOGREG_CLASS_WEIGHT,
                "random_state": SEED,
            },
            "tfidf_ablation": {
                "input_text_source": "existing complete router_input_text; no Transformer sequence truncation applies to TF-IDF",
                "lowercase": TFIDF_LOWERCASE,
                "ngram_range": TFIDF_NGRAM_RANGE,
                "min_df": TFIDF_MIN_DF,
                "max_features": TFIDF_MAX_FEATURES,
                "sublinear_tf": TFIDF_SUBLINEAR_TF,
                "dtype": "float32",
            },
            "threshold_selection": {
                "candidate_grid": [
                    float(x)
                    for x in THRESHOLDS
                ],
                "objective": [
                    "maximize 3-class balanced accuracy",
                    "maximize 3-class macro-F1",
                    "minimize special-route rate",
                    "maximize threshold",
                ],
                "calibration_only": True,
            },
            "outer_test_used": False,
            "representation_amendment": {
                "version": "0.2-candidate-preserving",
                "reason": "v0 omitted every candidate sentence due to 128-token right truncation",
                "max_seq_length": ENCODER_MAX_SEQ_LENGTH,
                "passage_window_tokens": PASSAGE_WINDOW_TOKENS,
                "passage_window_overlap_tokens": PASSAGE_WINDOW_OVERLAP_TOKENS,
                "pooling": "mean windows within passage; equal-weight mean over supplied passages",
            },
            "gold_labels_used_for_partitioning": False,
            "gold_labels_used_for_router_targets": True,
            "judge_api_calls_made": False,
            "judge_model_calls_made": False,
            "outer_fold_summaries": fold_summaries,
            "note": (
                "Version 0.1 was invalid for candidate-specific routing: the "
                "SentenceTransformer wrapper used a 128-token right-truncation "
                "and every full-context-first embedded input omitted its candidate sentence. "
                "Version 0.2 is a documented representation correction: each window "
                "contains the full question and candidate plus a window of one "
                "supplied context passage; every passage's content tokens must be "
                "covered by overlapping windows. Classifier fitting uses only the "
                "corresponding development partition; threshold selection uses "
                "only calibration. Outer-test rows and labels are not loaded."
            ),
        }

        json_dump(
            COMBINED_MANIFEST_PATH,
            combined,
        )

        print(
            "[4/4] Final file checks..."
        )

        for outer_fold in range(
            N_OUTER_FOLDS
        ):
            fold_root = (
                ROUTER_ROOT
                / f"outer_fold_{outer_fold}"
            )

            required_fold_files = [
                fold_root / "embedding_router.joblib",
                fold_root / "embedding_threshold_candidates.csv",
                fold_root / "embedding_calibration_predictions.parquet",
                fold_root / "tfidf_router.joblib",
                fold_root / "tfidf_threshold_candidates.csv",
                fold_root / "tfidf_calibration_predictions.parquet",
                fold_root / "embedding_development_embeddings.npy",
                fold_root / "embedding_calibration_embeddings.npy",
                fold_root / "embedding_window_audit.parquet",
                fold_root / "embedding_representation_manifest.json",
                fold_root / "fold_summary.json",
                fold_root / "frozen_routing_policy.json",
            ]

            missing_files = [
                str(path)
                for path in required_fold_files
                if not path.exists()
            ]

            if missing_files:
                fail(
                    f"Outer fold {outer_fold}: missing router artifacts: "
                    f"{missing_files}"
                )

        if not COMBINED_MANIFEST_PATH.exists():
            fail(
                "Combined router training manifest was not written."
            )

        print(
            "      PASS — five frozen outer-fold router packages"
        )
        print()
        print(
            f"Router root: {ROUTER_ROOT}"
        )
        print(
            f"Manifest   : {COMBINED_MANIFEST_PATH}"
        )
        print("=" * 78)
        return 0

    except Exception as exc:
        print()
        print("=" * 78)
        print("FAJC-RAG ROUTER V1 TRAINING FAILED")
        print("=" * 78)
        print(str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
