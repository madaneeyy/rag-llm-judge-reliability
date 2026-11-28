"""
27_consolidate_baseline_analysis.py

Offline scientific consolidation and analysis of the completed MEMERAG
baseline across the three locked judge configurations:

    local_qwen3_8b
    gemini_3_5_flash_lite
    groq_gpt_oss_120b

Important:
    - No API/model calls.
    - No raw baseline artifacts are modified.
    - No prompt/method tuning.
    - Gold labels are loaded only from the frozen canonical dataset.
    - Historical failure/event records in raw JSONL files are preserved and
      ignored for prediction aggregation.
    - Exactly one successful prediction is required for every frozen
      (language, query_id, sentence_id, outer_fold) key for every judge.

Outputs:
    reports/baseline_analysis_v1/
        baseline_overall_metrics.csv
        baseline_fold_metrics.csv
        baseline_language_metrics.csv
        baseline_failure_strata.csv
        baseline_pairwise_differences.csv
        baseline_operational_summary.csv
        baseline_query_cluster_confusion.parquet
        baseline_analysis_manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    balanced_accuracy_score,
    cohen_kappa_score,
    precision_recall_fscore_support,
)


# ============================================================================
# 1. PROJECT PATHS
# ============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CANONICAL_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "memerag_ext_canonical.parquet"
)

ASSIGNMENTS_PATH = (
    PROJECT_ROOT
    / "splits"
    / "memerag_ext_nested_assignments.parquet"
)

RUNS_ROOT = (
    PROJECT_ROOT
    / "experiments"
    / "runs"
    / "baseline"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "reports"
    / "baseline_analysis_v1"
)


# ============================================================================
# 2. LOCKED STUDY CONSTANTS
# ============================================================================

SEED = 42
DEFAULT_BOOTSTRAP_REPS = 10_000

EXPECTED_CANONICAL_SHA256 = (
    "8ff748cee9d31600c4ac003b014c7e36d85d083c8300650c9a1c9b7ca3853ad1"
)

EXPECTED_ASSIGNMENTS_SHA256 = (
    "a5691dcb56fc793bd6356c27ce766fdbc930456176771f20713e53ae45f39164"
)

PROMPT_VERSION = "baseline-factuality-v1"

EXPECTED_TOTAL_ROWS = 1352
EXPECTED_TOTAL_QUERIES = 750

EXPECTED_FOLDS = [0, 1, 2, 3, 4]

EXPECTED_QUERIES_PER_FOLD = {
    0: 150,
    1: 150,
    2: 150,
    3: 150,
    4: 150,
}

EXPECTED_SENTENCE_ROWS_PER_FOLD = {
    0: 274,
    1: 277,
    2: 271,
    3: 261,
    4: 269,
}

EXPECTED_LANGUAGES = [
    "DE",
    "EN",
    "ES",
    "FR",
    "HI",
]

EXPECTED_GOLD_VALUES = {
    "Supported",
    "Not Supported",
}

EXPECTED_FINE_COUNTS = {
    "Direct paraphrase": 456,
    "Logical conclusion": 404,
    "Adds new information": 233,
    "Other": 126,
    "Contradiction": 86,
    "Mis-referencing": 13,
    "Nuance shift": 11,
    "Wrong reasoning": 11,
    "Other mistake": 7,
    "Opinion as fact": 5,
}

PRIMARY_FAILURE_CATEGORIES = {
    "Adds new information",
    "Contradiction",
}

EXPLORATORY_FAILURE_CATEGORIES = {
    "Mis-referencing",
    "Nuance shift",
    "Wrong reasoning",
    "Other mistake",
    "Opinion as fact",
}

SUPPORTED_CONTROL_CATEGORIES = {
    "Direct paraphrase",
    "Logical conclusion",
}

JUDGES = {
    "local_qwen3_8b": {
        "provider": "ollama",
        "model": "qwen3:8b",
        "path": (
            RUNS_ROOT
            / "local_qwen3_8b"
        ),
        "manifest_schema": "qwen",
    },
    "gemini_3_5_flash_lite": {
        "provider": "google_gemini",
        "model": "gemini-3.5-flash-lite",
        "path": (
            RUNS_ROOT
            / "gemini_3_5_flash_lite"
        ),
        "manifest_schema": "hosted",
    },
    "groq_gpt_oss_120b": {
        "provider": "groq",
        "model": "openai/gpt-oss-120b",
        "path": (
            RUNS_ROOT
            / "groq_gpt_oss_120b"
        ),
        "manifest_schema": "hosted",
    },
}


# ============================================================================
# 3. RAW-ARTIFACT SAFETY
# ============================================================================

FORBIDDEN_GOLD_KEYS = {
    "gold_factuality",
    "gold_relevance",
    "gold_fine_grained_factuality",
    "gold_source",
    "raw_factuality_json",
    "raw_relevance_json",
    "raw_fine_grained_factuality_json",
}


# A valid successful judgment should contain these fields.
SUCCESS_REQUIRED_FIELDS = {
    "judge_id",
    "provider",
    "model",
    "prompt_version",
    "seed",
    "language",
    "query_id",
    "sentence_id",
    "outer_fold",
    "verdict",
    "rationale",
}


# A raw line that lacks a record_type is potentially an execution/event
# metadata record. It is allowed only when it is clearly not a prediction
# record. This prevents a malformed prediction from being silently ignored.
JUDGMENT_IDENTITY_KEYS = {
    "judge_id",
    "language",
    "query_id",
    "sentence_id",
    "outer_fold",
    "verdict",
    "rationale",
}


# ============================================================================
# 4. GENERIC HELPERS
# ============================================================================

def fail(message: str) -> None:
    raise RuntimeError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


def now_utc() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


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


def normalize_language(value: Any) -> str:
    return (
        str(value)
        .strip()
        .upper()
    )


def normalize_query_id(value: Any) -> str:
    return str(value)


def normalize_verdict(value: Any) -> str:
    value = str(value).strip()

    if value not in EXPECTED_GOLD_VALUES:
        fail(
            f"Invalid verdict {value!r}; "
            f"expected one of {sorted(EXPECTED_GOLD_VALUES)}"
        )

    return value


def normalize_category(value: Any) -> str:
    if pd.isna(value):
        fail(
            "Encountered missing fine-grained factuality category."
        )

    return str(value).strip()


def to_binary(label: str) -> int:
    if label == "Not Supported":
        return 0

    if label == "Supported":
        return 1

    fail(
        f"Cannot convert label to binary: {label!r}"
    )


def safe_float(value: Any) -> float | None:
    if value is None:
        return None

    try:
        number = float(value)
    except (
        TypeError,
        ValueError,
    ):
        return None

    if not math.isfinite(number):
        return None

    return number


def percentile_ci(
    values: np.ndarray,
    alpha: float = 0.05,
) -> tuple[float, float]:
    values = values[
        np.isfinite(values)
    ]

    if values.size == 0:
        return (
            math.nan,
            math.nan,
        )

    return (
        float(
            np.percentile(
                values,
                100.0 * alpha / 2.0,
            )
        ),
        float(
            np.percentile(
                values,
                100.0 * (1.0 - alpha / 2.0),
            )
        ),
    )


def json_keys_recursive(obj: Any) -> set[str]:
    keys: set[str] = set()

    if isinstance(obj, dict):
        for key, value in obj.items():
            keys.add(str(key))
            keys.update(
                json_keys_recursive(value)
            )

    elif isinstance(obj, list):
        for item in obj:
            keys.update(
                json_keys_recursive(item)
            )

    return keys


def load_jsonl(
    path: Path,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    with path.open(
        "r",
        encoding="utf-8",
    ) as handle:

        for line_number, line in enumerate(
            handle,
            start=1,
        ):
            line = line.rstrip("\r\n")

            if not line.strip():
                continue

            try:
                record = json.loads(line)

            except json.JSONDecodeError as exc:
                fail(
                    f"Invalid JSON in {path} "
                    f"line {line_number}: {exc}"
                )

            if not isinstance(record, dict):
                fail(
                    f"JSONL record in {path} "
                    f"line {line_number} is not an object."
                )

            records.append(record)

    return records


def write_csv(
    frame: pd.DataFrame,
    path: Path,
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    frame.to_csv(
        path,
        index=False,
    )


# ============================================================================
# 5. FROZEN DATASET + SPLIT VALIDATION
# ============================================================================

def load_and_validate_inputs() -> tuple[
    pd.DataFrame,
    pd.DataFrame,
]:
    if not CANONICAL_PATH.exists():
        fail(
            f"Missing canonical dataset: "
            f"{CANONICAL_PATH}"
        )

    if not ASSIGNMENTS_PATH.exists():
        fail(
            f"Missing assignments: "
            f"{ASSIGNMENTS_PATH}"
        )

    canonical_hash = sha256_file(
        CANONICAL_PATH
    )

    if canonical_hash != EXPECTED_CANONICAL_SHA256:
        fail(
            "Canonical SHA-256 mismatch.\n"
            f"Expected: {EXPECTED_CANONICAL_SHA256}\n"
            f"Observed: {canonical_hash}"
        )

    assignments_hash = sha256_file(
        ASSIGNMENTS_PATH
    )

    if assignments_hash != EXPECTED_ASSIGNMENTS_SHA256:
        fail(
            "Assignments SHA-256 mismatch.\n"
            f"Expected: {EXPECTED_ASSIGNMENTS_SHA256}\n"
            f"Observed: {assignments_hash}"
        )

    canonical = pd.read_parquet(
        CANONICAL_PATH
    )

    assignments = pd.read_parquet(
        ASSIGNMENTS_PATH
    )

    required_canonical = {
        "language",
        "query_id",
        "sentence_id",
        "query",
        "context_json",
        "sentence",
        "gold_factuality",
        "gold_fine_grained_factuality",
    }

    missing_canonical = (
        required_canonical
        - set(canonical.columns)
    )

    if missing_canonical:
        fail(
            "Canonical dataset missing columns: "
            f"{sorted(missing_canonical)}"
        )

    required_assignments = {
        "language",
        "query_id",
        "outer_fold",
    }

    missing_assignments = (
        required_assignments
        - set(assignments.columns)
    )

    if missing_assignments:
        fail(
            "Assignments missing columns: "
            f"{sorted(missing_assignments)}"
        )

    if len(canonical) != EXPECTED_TOTAL_ROWS:
        fail(
            "Canonical row-count mismatch: "
            f"expected {EXPECTED_TOTAL_ROWS}, "
            f"observed {len(canonical)}"
        )

    canonical = canonical.copy()
    assignments = assignments.copy()

    canonical["language"] = (
        canonical["language"]
        .map(normalize_language)
    )

    assignments["language"] = (
        assignments["language"]
        .map(normalize_language)
    )

    canonical["query_id"] = (
        canonical["query_id"]
        .map(normalize_query_id)
    )

    assignments["query_id"] = (
        assignments["query_id"]
        .map(normalize_query_id)
    )

    canonical["sentence_id"] = (
        canonical["sentence_id"]
        .astype(int)
    )

    assignments["outer_fold"] = (
        assignments["outer_fold"]
        .astype(int)
    )

    canonical["gold_factuality"] = (
        canonical["gold_factuality"]
        .astype(str)
        .str.strip()
    )

    canonical["gold_fine_grained_factuality"] = (
        canonical["gold_fine_grained_factuality"]
        .astype(str)
        .str.strip()
    )

    observed_gold_values = set(
        canonical["gold_factuality"]
        .unique()
    )

    if observed_gold_values != EXPECTED_GOLD_VALUES:
        fail(
            "Unexpected gold factuality values.\n"
            f"Expected: {sorted(EXPECTED_GOLD_VALUES)}\n"
            f"Observed: {sorted(observed_gold_values)}"
        )

    observed_languages = sorted(
        canonical["language"]
        .unique()
        .tolist()
    )

    if observed_languages != EXPECTED_LANGUAGES:
        fail(
            "Language mismatch.\n"
            f"Expected: {EXPECTED_LANGUAGES}\n"
            f"Observed: {observed_languages}"
        )

    observed_fine_counts = (
        canonical[
            "gold_fine_grained_factuality"
        ]
        .value_counts()
        .to_dict()
    )

    if observed_fine_counts != EXPECTED_FINE_COUNTS:
        fail(
            "Fine-grained category counts mismatch.\n"
            f"Expected: {EXPECTED_FINE_COUNTS}\n"
            f"Observed: {observed_fine_counts}"
        )

    canonical["query_key"] = (
        canonical["language"]
        + "::"
        + canonical["query_id"]
    )

    assignments["query_key"] = (
        assignments["language"]
        + "::"
        + assignments["query_id"]
    )

    if assignments["query_key"].duplicated().any():
        duplicated = (
            assignments.loc[
                assignments["query_key"]
                .duplicated(
                    keep=False
                ),
                "query_key",
            ]
            .drop_duplicates()
            .tolist()
        )

        fail(
            "Duplicate query_key values in "
            f"frozen assignments: {duplicated[:20]}"
        )

    if len(assignments) != EXPECTED_TOTAL_QUERIES:
        fail(
            "Assignments row-count mismatch: "
            f"expected {EXPECTED_TOTAL_QUERIES}, "
            f"observed {len(assignments)}"
        )

    if (
        assignments["query_key"].nunique()
        != EXPECTED_TOTAL_QUERIES
    ):
        fail(
            "Assignments do not contain exactly "
            f"{EXPECTED_TOTAL_QUERIES} unique queries."
        )

    observed_folds = sorted(
        assignments["outer_fold"]
        .unique()
        .tolist()
    )

    if observed_folds != EXPECTED_FOLDS:
        fail(
            "Unexpected outer folds: "
            f"{observed_folds}"
        )

    fold_query_counts = (
        assignments
        .groupby("outer_fold")["query_key"]
        .nunique()
        .to_dict()
    )

    if fold_query_counts != EXPECTED_QUERIES_PER_FOLD:
        fail(
            "Outer-fold query counts mismatch.\n"
            f"Expected: {EXPECTED_QUERIES_PER_FOLD}\n"
            f"Observed: {fold_query_counts}"
        )

    assignment_map = (
        assignments
        .set_index("query_key")[
            "outer_fold"
        ]
        .to_dict()
    )

    canonical["outer_fold"] = (
        canonical["query_key"]
        .map(assignment_map)
    )

    if canonical["outer_fold"].isna().any():
        missing_queries = (
            canonical.loc[
                canonical["outer_fold"].isna(),
                "query_key",
            ]
            .drop_duplicates()
            .tolist()
        )

        fail(
            "Canonical queries missing "
            f"outer-fold assignments: "
            f"{missing_queries[:20]}"
        )

    canonical["outer_fold"] = (
        canonical["outer_fold"]
        .astype(int)
    )

    query_fold_counts = (
        canonical
        .groupby("query_key")["outer_fold"]
        .nunique()
    )

    if (query_fold_counts != 1).any():
        fail(
            "At least one query occurs in "
            "multiple outer folds."
        )

    canonical["sentence_key"] = (
        canonical["language"]
        + "::"
        + canonical["query_id"]
        + "::"
        + canonical["sentence_id"].astype(str)
        + "::"
        + canonical["outer_fold"].astype(str)
    )

    if canonical["sentence_key"].duplicated().any():
        fail(
            "Duplicate sentence keys found "
            "in canonical dataset."
        )

    observed_sentence_counts = (
        canonical
        .groupby("outer_fold")
        .size()
        .to_dict()
    )

    if (
        observed_sentence_counts
        != EXPECTED_SENTENCE_ROWS_PER_FOLD
    ):
        fail(
            "Outer-fold sentence counts mismatch.\n"
            f"Expected: {EXPECTED_SENTENCE_ROWS_PER_FOLD}\n"
            f"Observed: {observed_sentence_counts}"
        )

    return (
        canonical,
        assignments,
    )


# ============================================================================
# 6. MANIFEST VALIDATION
# ============================================================================

def validate_manifest(
    judge_id: str,
    spec: dict[str, Any],
    fold: int,
    manifest: dict[str, Any],
    expected_rows: int,
) -> None:
    common_checks = {
        "experiment_id": "EXP1_2_BASELINE_LIVE",
        "status": "PASS",
        "judge_id": judge_id,
        "provider": spec["provider"],
        "model": spec["model"],
        "prompt_version": PROMPT_VERSION,
        "seed": SEED,
        "outer_fold": fold,
        "sentence_rows_in_fold": expected_rows,
        "gold_labels_sent_to_provider": False,
        "tools_enabled": False,
        "web_search_enabled": False,
        "external_retrieval_enabled": False,
        "expected_api_cost_usd": 0.0,
    }

    for field, expected in common_checks.items():
        observed = manifest.get(field)

        if observed != expected:
            fail(
                f"Manifest mismatch "
                f"{judge_id} fold {fold} "
                f"{field}: "
                f"expected {expected!r}, "
                f"observed {observed!r}"
            )

    schema = spec["manifest_schema"]

    if schema == "qwen":
        qwen_checks = {
            "gold_columns_loaded": False,
            "unique_successful_records_total": expected_rows,
            "remaining_incomplete_records": 0,
        }

        for field, expected in qwen_checks.items():
            observed = manifest.get(field)

            if observed != expected:
                fail(
                    f"Manifest mismatch "
                    f"{judge_id} fold {fold} "
                    f"{field}: "
                    f"expected {expected!r}, "
                    f"observed {observed!r}"
                )

    elif schema == "hosted":
        hosted_checks = {
            "gold_labels_loaded_by_runner": False,
            "successful_records_total_after_run": expected_rows,
            "remaining_incomplete_records_after_run": 0,
            "stopped_by_quota": False,
            "stop_reason": None,
        }

        for field, expected in hosted_checks.items():
            observed = manifest.get(field)

            if observed != expected:
                fail(
                    f"Manifest mismatch "
                    f"{judge_id} fold {fold} "
                    f"{field}: "
                    f"expected {expected!r}, "
                    f"observed {observed!r}"
                )

    else:
        fail(
            f"Unknown manifest schema "
            f"{schema!r} for {judge_id}"
        )

    # The Qwen runner records these frozen-input hashes.
    # Hosted manifests may also contain them.
    if (
        "canonical_sha256"
        in manifest
    ):
        if (
            manifest["canonical_sha256"]
            != EXPECTED_CANONICAL_SHA256
        ):
            fail(
                f"{judge_id} fold {fold} "
                "canonical_sha256 mismatch."
            )

    if (
        "assignments_sha256"
        in manifest
    ):
        if (
            manifest["assignments_sha256"]
            != EXPECTED_ASSIGNMENTS_SHA256
        ):
            fail(
                f"{judge_id} fold {fold} "
                "assignments_sha256 mismatch."
            )

    # Historical failure counts can legitimately be non-zero because
    # failed calls are append-only in the raw artifact and may predate the
    # final successful continuation. Therefore validate only type/range,
    # not equality to zero.
    for field in [
        "failed_records_added",
        "failure_records_added",
        "successful_records_added",
    ]:
        if field in manifest:
            value = manifest[field]

            if (
                not isinstance(value, int)
                or value < 0
            ):
                fail(
                    f"Invalid nonnegative integer "
                    f"{field} in {judge_id} "
                    f"fold {fold}: {value!r}"
                )


# ============================================================================
# 7. JUDGMENT RECORD VALIDATION
# ============================================================================

def make_key(
    judge_id: str,
    record: dict[str, Any],
) -> tuple[str, str, str, int, int]:
    try:
        language = normalize_language(
            record["language"]
        )

        query_id = normalize_query_id(
            record["query_id"]
        )

        sentence_id = int(
            record["sentence_id"]
        )

        outer_fold = int(
            record["outer_fold"]
        )

    except Exception as exc:
        fail(
            f"Could not construct frozen key "
            f"for {judge_id}: {exc}"
        )

    return (
        judge_id,
        language,
        query_id,
        sentence_id,
        outer_fold,
    )


def validate_no_gold_keys(
    judge_id: str,
    fold: int,
    line_number: int,
    record: dict[str, Any],
) -> None:
    keys = json_keys_recursive(
        record
    )

    leaked = sorted(
        keys.intersection(
            FORBIDDEN_GOLD_KEYS
        )
    )

    if leaked:
        fail(
            f"Gold-derived fields found in "
            f"{judge_id} fold {fold} "
            f"line {line_number}: {leaked}"
        )


def validate_success_record(
    judge_id: str,
    spec: dict[str, Any],
    fold: int,
    line_number: int,
    record: dict[str, Any],
) -> None:
    validate_no_gold_keys(
        judge_id,
        fold,
        line_number,
        record,
    )

    if (
        record.get("record_type")
        != "baseline_judgment"
    ):
        fail(
            f"Unexpected record_type for successful "
            f"record in {judge_id} fold {fold} "
            f"line {line_number}: "
            f"{record.get('record_type')!r}"
        )

    # Qwen's hardened runner explicitly records:
    #     status: "success"
    #
    # The hosted baseline runner's successful judgment records
    # do not contain this field. The record_type itself is the
    # discriminator for a successful judgment in that schema.
    if spec["manifest_schema"] == "qwen":
        if record.get("status") != "success":
            fail(
                f"Qwen successful record has invalid "
                f"status in {judge_id} fold {fold} "
                f"line {line_number}: "
                f"{record.get('status')!r}"
            )

    missing = sorted(
        SUCCESS_REQUIRED_FIELDS
        - set(record.keys())
    )

    if missing:
        fail(
            f"Completed record in "
            f"{judge_id} fold {fold} "
            f"line {line_number} is missing "
            f"required fields: {missing}"
        )

    expected_fields = {
        "judge_id": judge_id,
        "provider": spec["provider"],
        "model": spec["model"],
        "prompt_version": PROMPT_VERSION,
        "seed": SEED,
        "outer_fold": fold,
    }

    for field, expected in expected_fields.items():
        observed = record.get(field)

        if observed != expected:
            fail(
                f"Record mismatch {judge_id} "
                f"fold {fold} line {line_number} "
                f"{field}: "
                f"expected {expected!r}, "
                f"observed {observed!r}"
            )

    normalize_verdict(
        record["verdict"]
    )
def validate_failure_record(
    judge_id: str,
    spec: dict[str, Any],
    fold: int,
    line_number: int,
    record: dict[str, Any],
) -> None:
    validate_no_gold_keys(
        judge_id,
        fold,
        line_number,
        record,
    )

    if (
        record.get("record_type")
        != "baseline_failure"
    ):
        fail(
            f"Unexpected failure record_type "
            f"in {judge_id} fold {fold} "
            f"line {line_number}: "
            f"{record.get('record_type')!r}"
        )

    # As with successful records, Qwen explicitly stores
    # status="failure". Hosted runner failure records are
    # identified by record_type and may not contain status.
    if spec["manifest_schema"] == "qwen":
        if record.get("status") != "failure":
            fail(
                f"Qwen failure record has invalid "
                f"status in {judge_id} fold {fold} "
                f"line {line_number}: "
                f"{record.get('status')!r}"
            )
NONJUDGMENT_EVENT_TYPES = {
    "baseline_run_event",
}


# Hosted baseline artifacts can contain execution events that carry the
# current item's identity (language/query/sentence) but are not judgments.
# Older append-only artifacts may also contain an untyped event record.  These
# records are safe to ignore only when they have event/error metadata and do
# not contain prediction payload fields.
NONJUDGMENT_EVENT_MARKERS = {
    "event",
    "event_type",
    "message",
    "note",
    "request_error",
    "request_error_type",
}


def validate_nonjudgment_record(
    judge_id: str,
    spec: dict[str, Any],
    fold: int,
    line_number: int,
    record: dict[str, Any],
) -> None:
    """Validate and allow execution metadata/event records only.

    The raw baseline runners preserve operational events in the same JSONL as
    predictions.  Hosted events can legitimately include judge/query/sentence
    identity fields.  Those fields alone therefore do not make a record a
    judgment.

    Safety rules:
        - gold-derived fields are always forbidden;
        - an explicitly typed baseline_run_event is allowed only if it has no
          verdict/rationale/raw response/prediction payload;
        - an untyped record is allowed only when it has clear event/error
          markers and no prediction payload fields;
        - otherwise the record is rejected rather than silently discarded.
    """

    validate_no_gold_keys(
        judge_id,
        fold,
        line_number,
        record,
    )

    record_type = record.get("record_type")

    # A metadata/event record must never contain an actual judgment payload.
    forbidden_prediction_payload = {
        "verdict",
        "rationale",
        "raw_response",
    }

    payload_hits = sorted(
        set(record.keys()).intersection(
            forbidden_prediction_payload
        )
    )

    if payload_hits:
        fail(
            f"Non-judgment record in {judge_id} fold {fold} "
            f"line {line_number} contains prediction payload "
            f"fields: {payload_hits}"
        )

    # Explicitly typed execution event.  Identity fields are legitimate here.
    if record_type in NONJUDGMENT_EVENT_TYPES:
        return

    # Untyped execution metadata occurs in some historical hosted artifacts.
    # Permit it only when event/error markers make its role unambiguous.
    if record_type is None:
        marker_hits = sorted(
            set(record.keys()).intersection(
                NONJUDGMENT_EVENT_MARKERS
            )
        )

        if marker_hits:
            return

    suspicious = sorted(
        set(record.keys()).intersection(
            JUDGMENT_IDENTITY_KEYS
        )
    )

    if suspicious:
        fail(
            f"Untyped/non-judgment record in "
            f"{judge_id} fold {fold} "
            f"line {line_number} contains "
            f"prediction-like fields: {suspicious}"
        )

    # Unknown typed records are not silently accepted.
    if record_type is not None:
        fail(
            f"Unknown record_type in {judge_id} fold {fold} "
            f"line {line_number}: {record_type!r}"
        )


# ============================================================================
# 8. COLLECT ONE JUDGE
# ============================================================================

def collect_judge(
    judge_id: str,
    spec: dict[str, Any],
    canonical: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    dict[str, int],
]:
    output_rows: list[dict[str, Any]] = []

    expected_key_set: set[
        tuple[str, str, str, int, int]
    ] = set()

    for row in canonical.itertuples(
        index=False
    ):
        expected_key_set.add(
            (
                judge_id,
                str(row.language),
                str(row.query_id),
                int(row.sentence_id),
                int(row.outer_fold),
            )
        )

    counters = {
        "successful_records": 0,
        "historical_failure_records": 0,
        "nonjudgment_metadata_records": 0,
    }

    for fold in EXPECTED_FOLDS:
        expected_rows = (
            EXPECTED_SENTENCE_ROWS_PER_FOLD[
                fold
            ]
        )

        fold_path = (
            spec["path"]
            / f"outer_fold_{fold}.jsonl"
        )

        manifest_path = (
            spec["path"]
            / f"outer_fold_{fold}_manifest.json"
        )

        if not fold_path.exists():
            fail(
                f"Missing JSONL: {fold_path}"
            )

        if not manifest_path.exists():
            fail(
                f"Missing manifest: "
                f"{manifest_path}"
            )

        manifest = json_load(
            manifest_path
        )

        if not isinstance(
            manifest,
            dict,
        ):
            fail(
                f"Manifest is not an object: "
                f"{manifest_path}"
            )

        validate_manifest(
            judge_id,
            spec,
            fold,
            manifest,
            expected_rows,
        )

        records = load_jsonl(
            fold_path
        )

        seen_keys: set[
            tuple[str, str, str, int, int]
        ] = set()

        successful_this_fold = 0
        failure_this_fold = 0
        metadata_this_fold = 0

        for line_number, record in enumerate(
            records,
            start=1,
        ):
            record_type = record.get(
                "record_type"
            )

            if record_type == "baseline_judgment":
                validate_success_record(
                    judge_id,
                    spec,
                    fold,
                    line_number,
                    record,
                )

                successful_this_fold += 1

                key = make_key(
                    judge_id,
                    record,
                )

                if key in seen_keys:
                    fail(
                        f"Duplicate successful "
                        f"judgment key in "
                        f"{judge_id} fold {fold} "
                        f"line {line_number}: "
                        f"{key}"
                    )

                seen_keys.add(key)

                if key not in expected_key_set:
                    fail(
                        f"Unexpected successful "
                        f"judgment key in "
                        f"{judge_id} fold {fold} "
                        f"line {line_number}: "
                        f"{key}"
                    )

                output_rows.append(
                    {
                        "judge_id": judge_id,
                        "language": normalize_language(
                            record["language"]
                        ),
                        "query_id": normalize_query_id(
                            record["query_id"]
                        ),
                        "sentence_id": int(
                            record["sentence_id"]
                        ),
                        "outer_fold": int(
                            record["outer_fold"]
                        ),
                        "verdict": normalize_verdict(
                            record["verdict"]
                        ),
                        "rationale": str(
                            record.get(
                                "rationale",
                                "",
                            )
                        ).strip(),
                        "attempts_used": record.get(
                            "attempts_used"
                        ),
                        "request_latency_seconds": record.get(
                            "request_latency_seconds"
                        ),
                        "expected_api_cost_usd": record.get(
                            "expected_api_cost_usd"
                        ),
                        "usage": record.get(
                            "usage"
                        ),
                    }
                )

            elif record_type == "baseline_failure":
                validate_failure_record(
                    judge_id,
                    spec,
                    fold,
                    line_number,
                    record,
                )

                failure_this_fold += 1

            else:
                # This is the critical fix.
                #
                # Raw baseline JSONL artifacts can contain execution/event
                # metadata without a status field. Those records are not
                # predictions and must not be treated as malformed
                # judgments. They are retained in the raw artifact, but
                # excluded from scientific prediction aggregation.
                validate_nonjudgment_record(
                    judge_id,
                    spec,
                    fold,
                    line_number,
                    record,
                )

                metadata_this_fold += 1

        expected_fold_keys = {
            key
            for key in expected_key_set
            if key[-1] == fold
        }

        if seen_keys != expected_fold_keys:
            missing = sorted(
                expected_fold_keys
                - seen_keys
            )

            extra = sorted(
                seen_keys
                - expected_fold_keys
            )

            fail(
                f"{judge_id} fold {fold} "
                "exact-key mismatch.\n"
                f"Missing: {missing[:20]}\n"
                f"Extra: {extra[:20]}"
            )

        if successful_this_fold != expected_rows:
            fail(
                f"{judge_id} fold {fold}: "
                f"expected {expected_rows} "
                f"successful predictions, "
                f"observed {successful_this_fold}"
            )

        counters[
            "successful_records"
        ] += successful_this_fold

        counters[
            "historical_failure_records"
        ] += failure_this_fold

        counters[
            "nonjudgment_metadata_records"
        ] += metadata_this_fold

    result = pd.DataFrame(
        output_rows
    )

    if len(result) != EXPECTED_TOTAL_ROWS:
        fail(
            f"{judge_id}: expected "
            f"{EXPECTED_TOTAL_ROWS} successful "
            f"judgments, observed {len(result)}"
        )

    result["sentence_key"] = (
        result["language"]
        + "::"
        + result["query_id"]
        + "::"
        + result["sentence_id"].astype(str)
        + "::"
        + result["outer_fold"].astype(str)
    )

    if result["sentence_key"].duplicated().any():
        fail(
            f"{judge_id}: duplicate successful "
            "sentence keys after collection."
        )

    return (
        result,
        counters,
    )


# ============================================================================
# 9. METRICS
# ============================================================================

def metric_bundle(
    gold: np.ndarray,
    pred: np.ndarray,
) -> dict[str, float]:
    if len(gold) == 0:
        return {
            "n": 0,
            "accuracy": math.nan,
            "balanced_accuracy": math.nan,
            "kappa": math.nan,
            "supported_precision": math.nan,
            "supported_recall": math.nan,
            "supported_f1": math.nan,
            "not_supported_precision": math.nan,
            "not_supported_recall": math.nan,
            "not_supported_f1": math.nan,
        }

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            gold,
            pred,
            labels=[0, 1],
            average=None,
            zero_division=0,
        )
    )

    return {
        "n": int(len(gold)),
        "accuracy": float(
            np.mean(
                gold == pred
            )
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                gold,
                pred,
            )
        ),
        "kappa": float(
            cohen_kappa_score(
                gold,
                pred,
                labels=[0, 1],
            )
        ),
        "supported_precision": float(
            precision[1]
        ),
        "supported_recall": float(
            recall[1]
        ),
        "supported_f1": float(
            f1[1]
        ),
        "not_supported_precision": float(
            precision[0]
        ),
        "not_supported_recall": float(
            recall[0]
        ),
        "not_supported_f1": float(
            f1[0]
        ),
    }


# ============================================================================
# 10. BOOTSTRAP DATA STRUCTURES
# ============================================================================

def query_cluster_counts(
    df: pd.DataFrame,
) -> tuple[
    np.ndarray,
    np.ndarray,
]:
    query_codes, _ = pd.factorize(
        df["query_key"],
        sort=True,
    )

    query_codes = query_codes.astype(
        np.int64
    )

    gold = df[
        "gold_bin"
    ].to_numpy(
        dtype=np.int8
    )

    pred = df[
        "pred_bin"
    ].to_numpy(
        dtype=np.int8
    )

    n_queries = (
        int(query_codes.max()) + 1
    )

    pair_codes = (
        gold * 2 + pred
    )

    cluster_pairs = np.zeros(
        (
            n_queries,
            4,
        ),
        dtype=np.float64,
    )

    for pair_code in range(4):
        mask = (
            pair_codes == pair_code
        )

        if np.any(mask):
            cluster_pairs[
                :,
                pair_code,
            ] = np.bincount(
                query_codes[mask],
                minlength=n_queries,
            )

    return (
        cluster_pairs,
        query_codes,
    )


def bootstrap_kappa_balanced_accuracy(
    df: pd.DataFrame,
    reps: int,
    seed: int,
) -> dict[
    str,
    tuple[float, float],
]:
    cluster_pairs, _ = (
        query_cluster_counts(
            df
        )
    )

    n_queries = (
        cluster_pairs.shape[0]
    )

    rng = np.random.default_rng(
        seed
    )

    kappas = np.empty(
        reps,
        dtype=np.float64,
    )

    balanced_accuracies = np.empty(
        reps,
        dtype=np.float64,
    )

    for index in range(reps):
        sampled_queries = (
            rng.integers(
                0,
                n_queries,
                size=n_queries,
            )
        )

        multiplicities = np.bincount(
            sampled_queries,
            minlength=n_queries,
        ).astype(
            np.float64
        )

        tn, fp, fn, tp = (
            multiplicities
            @ cluster_pairs
        )

        total = (
            tn
            + fp
            + fn
            + tp
        )

        if total <= 0:
            kappas[index] = math.nan
            balanced_accuracies[index] = (
                math.nan
            )
            continue

        accuracy = (
            tn + tp
        ) / total

        true_zero = (
            tn + fp
        )

        true_one = (
            fn + tp
        )

        if true_zero <= 0:
            recall_zero = math.nan
        else:
            recall_zero = (
                tn / true_zero
            )

        if true_one <= 0:
            recall_one = math.nan
        else:
            recall_one = (
                tp / true_one
            )

        if (
            np.isnan(recall_zero)
            or np.isnan(recall_one)
        ):
            balanced_accuracies[index] = (
                math.nan
            )
        else:
            balanced_accuracies[index] = (
                recall_zero
                + recall_one
            ) / 2.0

        row_marginals = np.array(
            [
                tn + fp,
                fn + tp,
            ],
            dtype=np.float64,
        )

        column_marginals = np.array(
            [
                tn + fn,
                fp + tp,
            ],
            dtype=np.float64,
        )

        expected_agreement = (
            np.sum(
                row_marginals
                * column_marginals
            )
            / (total * total)
        )

        observed_agreement = (
            accuracy
        )

        denominator = (
            1.0 - expected_agreement
        )

        if abs(denominator) < 1e-15:
            kappas[index] = math.nan
        else:
            kappas[index] = (
                observed_agreement
                - expected_agreement
            ) / denominator

    kappa_ci = percentile_ci(
        kappas
    )

    ba_ci = percentile_ci(
        balanced_accuracies
    )

    return {
        "kappa": kappa_ci,
        "balanced_accuracy": ba_ci,
    }


def bootstrap_pairwise_difference(
    df: pd.DataFrame,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    reps: int,
    seed: int,
) -> dict[
    str,
    tuple[float, float],
]:
    query_codes, _ = pd.factorize(
        df["query_key"],
        sort=True,
    )

    query_codes = query_codes.astype(
        np.int64
    )

    gold = df[
        "gold_bin"
    ].to_numpy(
        dtype=np.int8
    )

    n_queries = (
        int(query_codes.max()) + 1
    )

    delta_accuracy_cluster = (
        np.bincount(
            query_codes,
            weights=(
                (pred_a == gold)
                .astype(np.float64)
                - (pred_b == gold)
                .astype(np.float64)
            ),
            minlength=n_queries,
        )
    )

    denominator_zero_cluster = np.bincount(
        query_codes[gold == 0],
        minlength=n_queries,
    ).astype(
        np.float64
    )

    denominator_one_cluster = np.bincount(
        query_codes[gold == 1],
        minlength=n_queries,
    ).astype(
        np.float64
    )

    correct_a_zero_cluster = np.bincount(
        query_codes[
            (gold == 0)
            & (pred_a == 0)
        ],
        minlength=n_queries,
    ).astype(
        np.float64
    )

    correct_b_zero_cluster = np.bincount(
        query_codes[
            (gold == 0)
            & (pred_b == 0)
        ],
        minlength=n_queries,
    ).astype(
        np.float64
    )

    correct_a_one_cluster = np.bincount(
        query_codes[
            (gold == 1)
            & (pred_a == 1)
        ],
        minlength=n_queries,
    ).astype(
        np.float64
    )

    correct_b_one_cluster = np.bincount(
        query_codes[
            (gold == 1)
            & (pred_b == 1)
        ],
        minlength=n_queries,
    ).astype(
        np.float64
    )

    rng = np.random.default_rng(
        seed
    )

    delta_accuracy = np.empty(
        reps,
        dtype=np.float64,
    )

    delta_balanced_accuracy = np.empty(
        reps,
        dtype=np.float64,
    )

    for index in range(reps):
        sampled_queries = (
            rng.integers(
                0,
                n_queries,
                size=n_queries,
            )
        )

        multiplicities = np.bincount(
            sampled_queries,
            minlength=n_queries,
        ).astype(
            np.float64
        )

        total_rows = (
            multiplicities.sum()
        )

        delta_accuracy[index] = (
            multiplicities
            @ delta_accuracy_cluster
        ) / total_rows

        total_zero = (
            multiplicities
            @ denominator_zero_cluster
        )

        total_one = (
            multiplicities
            @ denominator_one_cluster
        )

        if (
            total_zero <= 0
            or total_one <= 0
        ):
            delta_balanced_accuracy[index] = (
                math.nan
            )
            continue

        recall_a_zero = (
            multiplicities
            @ correct_a_zero_cluster
        ) / total_zero

        recall_b_zero = (
            multiplicities
            @ correct_b_zero_cluster
        ) / total_zero

        recall_a_one = (
            multiplicities
            @ correct_a_one_cluster
        ) / total_one

        recall_b_one = (
            multiplicities
            @ correct_b_one_cluster
        ) / total_one

        ba_a = (
            recall_a_zero
            + recall_a_one
        ) / 2.0

        ba_b = (
            recall_b_zero
            + recall_b_one
        ) / 2.0

        delta_balanced_accuracy[index] = (
            ba_a - ba_b
        )

    return {
        "accuracy": percentile_ci(
            delta_accuracy
        ),
        "balanced_accuracy": percentile_ci(
            delta_balanced_accuracy
        ),
    }


# ============================================================================
# 11. PREPARE MERGED FRAMES
# ============================================================================

def prepare_merged_frame(
    canonical: pd.DataFrame,
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    base = canonical[
        [
            "language",
            "query_id",
            "sentence_id",
            "outer_fold",
            "query_key",
            "sentence_key",
            "gold_factuality",
            "gold_fine_grained_factuality",
        ]
    ].copy()

    base["gold_bin"] = (
        base["gold_factuality"]
        .map(to_binary)
        .astype(np.int8)
    )

    merged = base.merge(
        predictions[
            [
                "language",
                "query_id",
                "sentence_id",
                "outer_fold",
                "verdict",
                "rationale",
                "attempts_used",
                "request_latency_seconds",
                "expected_api_cost_usd",
                "usage",
            ]
        ],
        on=[
            "language",
            "query_id",
            "sentence_id",
            "outer_fold",
        ],
        how="left",
        validate="one_to_one",
    )

    if merged["verdict"].isna().any():
        missing = (
            merged.loc[
                merged["verdict"].isna(),
                [
                    "language",
                    "query_id",
                    "sentence_id",
                    "outer_fold",
                ],
            ]
            .head(20)
            .to_dict("records")
        )

        fail(
            "Missing predictions after merge: "
            f"{missing}"
        )

    merged["pred_bin"] = (
        merged["verdict"]
        .map(to_binary)
        .astype(np.int8)
    )

    return merged


# ============================================================================
# 12. OVERALL METRICS
# ============================================================================

def compute_overall_metrics(
    frames: dict[str, pd.DataFrame],
    bootstrap_reps: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for judge_id, frame in frames.items():
        gold = frame[
            "gold_bin"
        ].to_numpy(
            dtype=np.int8
        )

        pred = frame[
            "pred_bin"
        ].to_numpy(
            dtype=np.int8
        )

        metrics = metric_bundle(
            gold,
            pred,
        )

        bootstrap = (
            bootstrap_kappa_balanced_accuracy(
                frame,
                reps=bootstrap_reps,
                seed=SEED,
            )
        )

        rows.append(
            {
                "judge_id": judge_id,
                **metrics,
                "kappa_ci95_low": (
                    bootstrap["kappa"][0]
                ),
                "kappa_ci95_high": (
                    bootstrap["kappa"][1]
                ),
                "balanced_accuracy_ci95_low": (
                    bootstrap[
                        "balanced_accuracy"
                    ][0]
                ),
                "balanced_accuracy_ci95_high": (
                    bootstrap[
                        "balanced_accuracy"
                    ][1]
                ),
            }
        )

    return pd.DataFrame(
        rows
    )


# ============================================================================
# 13. FOLD METRICS
# ============================================================================

def compute_fold_metrics(
    frames: dict[str, pd.DataFrame],
    bootstrap_reps: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for judge_id, frame in frames.items():
        for fold in EXPECTED_FOLDS:
            subset = frame[
                frame["outer_fold"] == fold
            ].copy()

            expected_n = (
                EXPECTED_SENTENCE_ROWS_PER_FOLD[
                    fold
                ]
            )

            if len(subset) != expected_n:
                fail(
                    f"{judge_id} fold {fold}: "
                    f"expected {expected_n} rows, "
                    f"observed {len(subset)}"
                )

            metrics = metric_bundle(
                subset[
                    "gold_bin"
                ].to_numpy(
                    dtype=np.int8
                ),
                subset[
                    "pred_bin"
                ].to_numpy(
                    dtype=np.int8
                ),
            )

            bootstrap = (
                bootstrap_kappa_balanced_accuracy(
                    subset,
                    reps=bootstrap_reps,
                    seed=SEED + fold,
                )
            )

            rows.append(
                {
                    "judge_id": judge_id,
                    "outer_fold": fold,
                    **metrics,
                    "kappa_ci95_low": (
                        bootstrap["kappa"][0]
                    ),
                    "kappa_ci95_high": (
                        bootstrap["kappa"][1]
                    ),
                    "balanced_accuracy_ci95_low": (
                        bootstrap[
                            "balanced_accuracy"
                        ][0]
                    ),
                    "balanced_accuracy_ci95_high": (
                        bootstrap[
                            "balanced_accuracy"
                        ][1]
                    ),
                }
            )

    return pd.DataFrame(
        rows
    )


# ============================================================================
# 14. LANGUAGE METRICS
# ============================================================================

def compute_language_metrics(
    frames: dict[str, pd.DataFrame],
    bootstrap_reps: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for judge_id, frame in frames.items():
        for language_index, language in enumerate(
            EXPECTED_LANGUAGES
        ):
            subset = frame[
                frame["language"] == language
            ].copy()

            if len(subset) == 0:
                fail(
                    f"{judge_id}: no rows for "
                    f"language {language}"
                )

            metrics = metric_bundle(
                subset[
                    "gold_bin"
                ].to_numpy(
                    dtype=np.int8
                ),
                subset[
                    "pred_bin"
                ].to_numpy(
                    dtype=np.int8
                ),
            )

            bootstrap = (
                bootstrap_kappa_balanced_accuracy(
                    subset,
                    reps=bootstrap_reps,
                    seed=(
                        SEED
                        + language_index
                    ),
                )
            )

            rows.append(
                {
                    "judge_id": judge_id,
                    "language": language,
                    **metrics,
                    "kappa_ci95_low": (
                        bootstrap["kappa"][0]
                    ),
                    "kappa_ci95_high": (
                        bootstrap["kappa"][1]
                    ),
                    "balanced_accuracy_ci95_low": (
                        bootstrap[
                            "balanced_accuracy"
                        ][0]
                    ),
                    "balanced_accuracy_ci95_high": (
                        bootstrap[
                            "balanced_accuracy"
                        ][1]
                    ),
                }
            )

    return pd.DataFrame(
        rows
    )


# ============================================================================
# 15. FAILURE-CONDITIONED STRATA
# ============================================================================

def category_role(
    category: str,
) -> str:
    if category in PRIMARY_FAILURE_CATEGORIES:
        return "primary_failure"

    if category in EXPLORATORY_FAILURE_CATEGORIES:
        return "exploratory_failure"

    if category in SUPPORTED_CONTROL_CATEGORIES:
        return "supported_control"

    return "unclassified"


def bootstrap_failure_miss_rate(
    subset: pd.DataFrame,
    reps: int,
    seed: int,
) -> tuple[float, float]:
    category = subset[
        "gold_fine_grained_factuality"
    ].unique()

    if len(category) != 1:
        fail(
            "Failure miss-rate bootstrap received "
            "multiple fine-grained categories."
        )

    query_codes, _ = pd.factorize(
        subset["query_key"],
        sort=True,
    )

    query_codes = query_codes.astype(
        np.int64
    )

    pred_supported = (
        subset["pred_bin"]
        .to_numpy(
            dtype=np.int8
        )
        == 1
    )

    n_queries = (
        int(query_codes.max()) + 1
    )

    denominator_cluster = (
        np.bincount(
            query_codes,
            minlength=n_queries,
        )
        .astype(np.float64)
    )

    supported_cluster = (
        np.bincount(
            query_codes,
            weights=(
                pred_supported
                .astype(np.float64)
            ),
            minlength=n_queries,
        )
    )

    rng = np.random.default_rng(
        seed
    )

    rates = np.empty(
        reps,
        dtype=np.float64,
    )

    for index in range(reps):
        sampled_queries = (
            rng.integers(
                0,
                n_queries,
                size=n_queries,
            )
        )

        multiplicities = (
            np.bincount(
                sampled_queries,
                minlength=n_queries,
            )
            .astype(np.float64)
        )

        denominator = (
            multiplicities
            @ denominator_cluster
        )

        numerator = (
            multiplicities
            @ supported_cluster
        )

        if denominator <= 0:
            rates[index] = math.nan
        else:
            rates[index] = (
                numerator
                / denominator
            )

    return percentile_ci(
        rates
    )


def compute_failure_strata(
    frames: dict[str, pd.DataFrame],
    bootstrap_reps: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    categories = list(
        EXPECTED_FINE_COUNTS.keys()
    )

    for judge_id, frame in frames.items():
        for category in categories:
            subset = frame[
                frame[
                    "gold_fine_grained_factuality"
                ]
                == category
            ].copy()

            expected_n = (
                EXPECTED_FINE_COUNTS[
                    category
                ]
            )

            if len(subset) != expected_n:
                fail(
                    f"{judge_id} category "
                    f"{category!r}: "
                    f"expected {expected_n}, "
                    f"observed {len(subset)}"
                )

            predicted_supported_n = int(
                np.sum(
                    subset[
                        "pred_bin"
                    ].to_numpy(
                        dtype=np.int8
                    )
                    == 1
                )
            )

            miss_rate = (
                predicted_supported_n
                / len(subset)
            )

            ci_low, ci_high = (
                bootstrap_failure_miss_rate(
                    subset,
                    reps=bootstrap_reps,
                    seed=SEED,
                )
            )

            gold_values = (
                subset[
                    "gold_factuality"
                ]
                .drop_duplicates()
                .tolist()
            )

            if len(gold_values) != 1:
                fail(
                    f"Category {category!r} "
                    "has mixed coarse gold factuality."
                )

            rows.append(
                {
                    "judge_id": judge_id,
                    "fine_grained_category": category,
                    "category_role": category_role(
                        category
                    ),
                    "gold_factuality": gold_values[0],
                    "n": int(len(subset)),
                    "predicted_supported_n": (
                        predicted_supported_n
                    ),
                    "predicted_not_supported_n": (
                        len(subset)
                        - predicted_supported_n
                    ),
                    "miss_rate": miss_rate,
                    "miss_rate_ci95_low": ci_low,
                    "miss_rate_ci95_high": ci_high,
                }
            )

    return pd.DataFrame(
        rows
    )


# ============================================================================
# 16. DESCRIPTIVE PAIRWISE JUDGE COMPARISONS
# ============================================================================

def compute_pairwise_differences(
    frames: dict[str, pd.DataFrame],
    bootstrap_reps: int,
) -> pd.DataFrame:
    judge_ids = sorted(
        frames.keys()
    )

    rows: list[dict[str, Any]] = []

    for judge_a, judge_b in itertools.combinations(
        judge_ids,
        2,
    ):
        a = frames[judge_a][
            [
                "language",
                "query_id",
                "sentence_id",
                "outer_fold",
                "query_key",
                "gold_bin",
                "pred_bin",
            ]
        ].copy()

        b = frames[judge_b][
            [
                "language",
                "query_id",
                "sentence_id",
                "outer_fold",
                "pred_bin",
            ]
        ].copy()

        merged = a.merge(
            b,
            on=[
                "language",
                "query_id",
                "sentence_id",
                "outer_fold",
            ],
            how="inner",
            validate="one_to_one",
            suffixes=(
                "_a",
                "_b",
            ),
        )

        if len(merged) != EXPECTED_TOTAL_ROWS:
            fail(
                f"Pairwise merge "
                f"{judge_a} vs {judge_b}: "
                f"expected {EXPECTED_TOTAL_ROWS}, "
                f"observed {len(merged)}"
            )

        gold = merged[
            "gold_bin"
        ].to_numpy(
            dtype=np.int8
        )

        pred_a = merged[
            "pred_bin_a"
        ].to_numpy(
            dtype=np.int8
        )

        pred_b = merged[
            "pred_bin_b"
        ].to_numpy(
            dtype=np.int8
        )

        metrics_a = metric_bundle(
            gold,
            pred_a,
        )

        metrics_b = metric_bundle(
            gold,
            pred_b,
        )

        bootstrap = (
            bootstrap_pairwise_difference(
                merged,
                pred_a,
                pred_b,
                reps=bootstrap_reps,
                seed=SEED,
            )
        )

        rows.append(
            {
                "judge_a": judge_a,
                "judge_b": judge_b,
                "n": int(len(merged)),
                "same_verdict_rate": float(
                    np.mean(
                        pred_a == pred_b
                    )
                ),
                "discordant_n": int(
                    np.sum(
                        pred_a != pred_b
                    )
                ),
                "judge_a_accuracy": (
                    metrics_a[
                        "accuracy"
                    ]
                ),
                "judge_b_accuracy": (
                    metrics_b[
                        "accuracy"
                    ]
                ),
                "accuracy_difference_a_minus_b": (
                    metrics_a["accuracy"]
                    - metrics_b["accuracy"]
                ),
                "accuracy_difference_ci95_low": (
                    bootstrap[
                        "accuracy"
                    ][0]
                ),
                "accuracy_difference_ci95_high": (
                    bootstrap[
                        "accuracy"
                    ][1]
                ),
                "judge_a_balanced_accuracy": (
                    metrics_a[
                        "balanced_accuracy"
                    ]
                ),
                "judge_b_balanced_accuracy": (
                    metrics_b[
                        "balanced_accuracy"
                    ]
                ),
                "balanced_accuracy_difference_a_minus_b": (
                    metrics_a[
                        "balanced_accuracy"
                    ]
                    - metrics_b[
                        "balanced_accuracy"
                    ]
                ),
                "balanced_accuracy_difference_ci95_low": (
                    bootstrap[
                        "balanced_accuracy"
                    ][0]
                ),
                "balanced_accuracy_difference_ci95_high": (
                    bootstrap[
                        "balanced_accuracy"
                    ][1]
                ),
                "judge_a_kappa": (
                    metrics_a[
                        "kappa"
                    ]
                ),
                "judge_b_kappa": (
                    metrics_b[
                        "kappa"
                    ]
                ),
                "kappa_difference_a_minus_b": (
                    metrics_a[
                        "kappa"
                    ]
                    - metrics_b[
                        "kappa"
                    ]
                ),
            }
        )

    return pd.DataFrame(
        rows
    )


# ============================================================================
# 17. OPERATIONAL METRICS
# ============================================================================

def extract_token_usage(
    usage: Any,
) -> tuple[
    float | None,
    float | None,
    float | None,
]:
    if not isinstance(
        usage,
        dict,
    ):
        return (
            None,
            None,
            None,
        )

    def first_numeric(
        candidates: list[str],
    ) -> float | None:
        for key in candidates:
            if key not in usage:
                continue

            value = safe_float(
                usage.get(key)
            )

            if value is not None:
                return value

        return None

    input_tokens = first_numeric(
        [
            "prompt_tokens",
            "input_tokens",
            "prompt_eval_count",
        ]
    )

    output_tokens = first_numeric(
        [
            "completion_tokens",
            "output_tokens",
            "eval_count",
        ]
    )

    total_tokens = first_numeric(
        [
            "total_tokens",
        ]
    )

    if (
        total_tokens is None
        and input_tokens is not None
        and output_tokens is not None
    ):
        total_tokens = (
            input_tokens
            + output_tokens
        )

    return (
        input_tokens,
        output_tokens,
        total_tokens,
    )


def compute_operational_summary(
    frames: dict[str, pd.DataFrame],
    record_counters: dict[str, dict[str, int]],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for judge_id, frame in frames.items():
        attempts = pd.to_numeric(
            frame[
                "attempts_used"
            ],
            errors="coerce",
        )

        latency = pd.to_numeric(
            frame[
                "request_latency_seconds"
            ],
            errors="coerce",
        )

        cost = pd.to_numeric(
            frame[
                "expected_api_cost_usd"
            ],
            errors="coerce",
        )

        input_tokens_values: list[
            float
        ] = []

        output_tokens_values: list[
            float
        ] = []

        total_tokens_values: list[
            float
        ] = []

        for usage in frame["usage"]:
            (
                input_tokens,
                output_tokens,
                total_tokens,
            ) = extract_token_usage(
                usage
            )

            if input_tokens is not None:
                input_tokens_values.append(
                    input_tokens
                )

            if output_tokens is not None:
                output_tokens_values.append(
                    output_tokens
                )

            if total_tokens is not None:
                total_tokens_values.append(
                    total_tokens
                )

        counters = record_counters[
            judge_id
        ]

        rows.append(
            {
                "judge_id": judge_id,
                "successful_judgments": (
                    counters[
                        "successful_records"
                    ]
                ),
                "historical_failure_records": (
                    counters[
                        "historical_failure_records"
                    ]
                ),
                "nonjudgment_metadata_records": (
                    counters[
                        "nonjudgment_metadata_records"
                    ]
                ),
                "records_with_attempt_count": int(
                    attempts.notna().sum()
                ),
                "mean_attempts": (
                    float(
                        attempts.mean()
                    )
                    if attempts.notna().any()
                    else math.nan
                ),
                "max_attempts": (
                    float(
                        attempts.max()
                    )
                    if attempts.notna().any()
                    else math.nan
                ),
                "mean_latency_seconds": (
                    float(
                        latency.mean()
                    )
                    if latency.notna().any()
                    else math.nan
                ),
                "median_latency_seconds": (
                    float(
                        latency.median()
                    )
                    if latency.notna().any()
                    else math.nan
                ),
                "p95_latency_seconds": (
                    float(
                        latency.quantile(
                            0.95
                        )
                    )
                    if latency.notna().any()
                    else math.nan
                ),
                "total_expected_api_cost_usd": (
                    float(
                        cost.sum()
                    )
                    if cost.notna().any()
                    else math.nan
                ),
                "cost_records_observed": int(
                    cost.notna().sum()
                ),
                "mean_input_tokens": (
                    float(
                        np.mean(
                            input_tokens_values
                        )
                    )
                    if input_tokens_values
                    else math.nan
                ),
                "mean_output_tokens": (
                    float(
                        np.mean(
                            output_tokens_values
                        )
                    )
                    if output_tokens_values
                    else math.nan
                ),
                "mean_total_tokens": (
                    float(
                        np.mean(
                            total_tokens_values
                        )
                    )
                    if total_tokens_values
                    else math.nan
                ),
                "input_token_records_observed": (
                    len(
                        input_tokens_values
                    )
                ),
                "output_token_records_observed": (
                    len(
                        output_tokens_values
                    )
                ),
                "total_token_records_observed": (
                    len(
                        total_tokens_values
                    )
                ),
            }
        )

    return pd.DataFrame(
        rows
    )


# ============================================================================
# 18. QUERY-CLUSTER CONFUSION EXPORT
# ============================================================================

def build_query_cluster_confusion(
    frames: dict[str, pd.DataFrame],
    canonical: pd.DataFrame,
) -> pd.DataFrame:
    result = canonical[
        [
            "language",
            "query_id",
            "sentence_id",
            "outer_fold",
            "query_key",
            "sentence_key",
            "gold_factuality",
            "gold_fine_grained_factuality",
        ]
    ].copy()

    for judge_id, frame in frames.items():
        predictions = frame[
            [
                "language",
                "query_id",
                "sentence_id",
                "outer_fold",
                "verdict",
            ]
        ].copy()

        predictions = predictions.rename(
            columns={
                "verdict": (
                    f"{judge_id}_verdict"
                )
            }
        )

        result = result.merge(
            predictions,
            on=[
                "language",
                "query_id",
                "sentence_id",
                "outer_fold",
            ],
            how="left",
            validate="one_to_one",
        )

    for judge_id in frames:
        column = (
            f"{judge_id}_verdict"
        )

        if result[column].isna().any():
            fail(
                f"Missing predictions in "
                f"query-cluster table: {column}"
            )

    return (
        result
        .sort_values(
            [
                "language",
                "query_id",
                "sentence_id",
            ],
            kind="mergesort",
        )
        .reset_index(
            drop=True
        )
    )


# ============================================================================
# 19. ANALYSIS MANIFEST
# ============================================================================

def build_analysis_manifest(
    canonical: pd.DataFrame,
    assignments: pd.DataFrame,
    frames: dict[str, pd.DataFrame],
    record_counters: dict[str, dict[str, int]],
    bootstrap_reps: int,
) -> dict[str, Any]:
    script_path = Path(__file__).resolve()

    return {
        "analysis_name": (
            "MEMERAG baseline "
            "consolidation and analysis v1"
        ),
        "analysis_timestamp_utc": now_utc(),
        "script_path": str(
            script_path
        ),
        "script_sha256": sha256_file(
            script_path
        ),
        "project_root": str(
            PROJECT_ROOT
        ),
        "canonical_path": str(
            CANONICAL_PATH
        ),
        "assignments_path": str(
            ASSIGNMENTS_PATH
        ),
        "canonical_sha256": sha256_file(
            CANONICAL_PATH
        ),
        "assignments_sha256": sha256_file(
            ASSIGNMENTS_PATH
        ),
        "canonical_rows": int(
            len(canonical)
        ),
        "canonical_unique_queries": int(
            canonical[
                "query_key"
            ].nunique()
        ),
        "languages": sorted(
            canonical[
                "language"
            ]
            .unique()
            .tolist()
        ),
        "outer_fold_sentence_counts": {
            str(k): int(v)
            for k, v in (
                EXPECTED_SENTENCE_ROWS_PER_FOLD
                .items()
            )
        },
        "outer_fold_query_counts": {
            str(k): int(v)
            for k, v in (
                EXPECTED_QUERIES_PER_FOLD
                .items()
            )
        },
        "prompt_version": PROMPT_VERSION,
        "seed": SEED,
        "bootstrap_reps": bootstrap_reps,
        "primary_metrics": [
            "cohen_kappa",
            "balanced_accuracy",
        ],
        "secondary_metrics": [
            "accuracy",
            "supported_precision",
            "supported_recall",
            "supported_f1",
            "not_supported_precision",
            "not_supported_recall",
            "not_supported_f1",
        ],
        "failure_conditioned_metric": (
            "P(judge predicts Supported | "
            "gold fine-grained category)"
        ),
        "primary_failure_categories": sorted(
            PRIMARY_FAILURE_CATEGORIES
        ),
        "exploratory_failure_categories": sorted(
            EXPLORATORY_FAILURE_CATEGORIES
        ),
        "supported_control_categories": sorted(
            SUPPORTED_CONTROL_CATEGORIES
        ),
        "judge_configurations": {
            judge_id: {
                "provider": spec["provider"],
                "model": spec["model"],
                "manifest_schema": spec[
                    "manifest_schema"
                ],
                "artifact_path": str(
                    spec["path"]
                ),
                "successful_judgments": int(
                    len(
                        frames[judge_id]
                    )
                ),
                "historical_failure_records": int(
                    record_counters[
                        judge_id
                    ][
                        "historical_failure_records"
                    ]
                ),
                "nonjudgment_metadata_records": int(
                    record_counters[
                        judge_id
                    ][
                        "nonjudgment_metadata_records"
                    ]
                ),
            }
            for judge_id, spec
            in JUDGES.items()
        },
        "api_calls_made_by_analysis": False,
        "model_calls_made_by_analysis": False,
        "raw_artifacts_modified": False,
        "gold_labels_sent_to_judges_by_analysis": False,
        "note": (
            "Offline consolidation only. "
            "Raw judgment artifacts remain unchanged. "
            "Historical failure/event records are "
            "not treated as predictions."
        ),
    }


# ============================================================================
# 20. OUTPUT POLICY
# ============================================================================

def ensure_output_policy(
    overwrite: bool,
) -> None:
    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_names = [
        "baseline_overall_metrics.csv",
        "baseline_fold_metrics.csv",
        "baseline_language_metrics.csv",
        "baseline_failure_strata.csv",
        "baseline_pairwise_differences.csv",
        "baseline_operational_summary.csv",
        "baseline_query_cluster_confusion.parquet",
        "baseline_analysis_manifest.json",
    ]

    existing = [
        OUTPUT_ROOT / name
        for name in output_names
        if (
            OUTPUT_ROOT / name
        ).exists()
    ]

    if existing and not overwrite:
        fail(
            "Analysis outputs already exist. "
            "No files were modified.\n\n"
            "Existing outputs:\n"
            + "\n".join(
                f"  {path}"
                for path in existing
            )
            + "\n\n"
            "Use --overwrite intentionally "
            "when replacing them."
        )


def write_outputs(
    overall: pd.DataFrame,
    folds: pd.DataFrame,
    languages: pd.DataFrame,
    failures: pd.DataFrame,
    pairwise: pd.DataFrame,
    operational: pd.DataFrame,
    confusion: pd.DataFrame,
    manifest: dict[str, Any],
) -> None:
    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    write_csv(
        overall,
        OUTPUT_ROOT
        / "baseline_overall_metrics.csv",
    )

    write_csv(
        folds,
        OUTPUT_ROOT
        / "baseline_fold_metrics.csv",
    )

    write_csv(
        languages,
        OUTPUT_ROOT
        / "baseline_language_metrics.csv",
    )

    write_csv(
        failures,
        OUTPUT_ROOT
        / "baseline_failure_strata.csv",
    )

    write_csv(
        pairwise,
        OUTPUT_ROOT
        / "baseline_pairwise_differences.csv",
    )

    write_csv(
        operational,
        OUTPUT_ROOT
        / "baseline_operational_summary.csv",
    )

    confusion.to_parquet(
        OUTPUT_ROOT
        / "baseline_query_cluster_confusion.parquet",
        index=False,
    )

    (
        OUTPUT_ROOT
        / "baseline_analysis_manifest.json"
    ).write_text(
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


# ============================================================================
# 21. FINAL OUTPUT AUDIT
# ============================================================================

def final_output_audit(
    overall: pd.DataFrame,
    folds: pd.DataFrame,
    languages: pd.DataFrame,
    failures: pd.DataFrame,
    pairwise: pd.DataFrame,
    operational: pd.DataFrame,
    confusion: pd.DataFrame,
) -> None:
    if (
        set(overall["judge_id"])
        != set(JUDGES)
    ):
        fail(
            "Overall metrics do not contain "
            "exactly the locked judges."
        )

    if len(overall) != 3:
        fail(
            f"Expected 3 overall rows, "
            f"observed {len(overall)}"
        )

    expected_fold_rows = (
        3 * len(EXPECTED_FOLDS)
    )

    if len(folds) != expected_fold_rows:
        fail(
            f"Expected {expected_fold_rows} "
            f"fold rows, observed {len(folds)}"
        )

    expected_language_rows = (
        3 * len(EXPECTED_LANGUAGES)
    )

    if (
        len(languages)
        != expected_language_rows
    ):
        fail(
            f"Expected {expected_language_rows} "
            f"language rows, "
            f"observed {len(languages)}"
        )

    expected_failure_rows = (
        3 * len(EXPECTED_FINE_COUNTS)
    )

    if (
        len(failures)
        != expected_failure_rows
    ):
        fail(
            f"Expected {expected_failure_rows} "
            f"failure-stratum rows, "
            f"observed {len(failures)}"
        )

    if len(pairwise) != 3:
        fail(
            f"Expected 3 pairwise rows, "
            f"observed {len(pairwise)}"
        )

    if len(operational) != 3:
        fail(
            f"Expected 3 operational rows, "
            f"observed {len(operational)}"
        )

    if (
        len(confusion)
        != EXPECTED_TOTAL_ROWS
    ):
        fail(
            f"Expected {EXPECTED_TOTAL_ROWS} "
            f"confusion rows, "
            f"observed {len(confusion)}"
        )


# ============================================================================
# 22. ARGUMENTS
# ============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Offline consolidation and analysis "
            "of the locked MEMERAG baseline."
        )
    )

    parser.add_argument(
        "--bootstrap-reps",
        type=int,
        default=DEFAULT_BOOTSTRAP_REPS,
        help=(
            "Number of query-cluster bootstrap "
            f"replicates. Default: "
            f"{DEFAULT_BOOTSTRAP_REPS}"
        ),
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help=(
            f"Locked seed. Default: {SEED}"
        ),
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Replace existing analysis outputs."
        ),
    )

    return parser.parse_args()


# ============================================================================
# 23. MAIN
# ============================================================================

def main() -> int:
    args = parse_args()

    if args.bootstrap_reps <= 0:
        fail(
            "--bootstrap-reps must be greater than zero."
        )

    if args.seed != SEED:
        fail(
            f"The analysis seed is locked at {SEED}; "
            f"received {args.seed}."
        )

    print(
        "=" * 78
    )
    print(
        "MEMERAG BASELINE CONSOLIDATION / ANALYSIS V1"
    )
    print(
        "=" * 78
    )
    print(
        f"Project root      : {PROJECT_ROOT}"
    )
    print(
        f"Canonical dataset : {CANONICAL_PATH}"
    )
    print(
        f"Assignments       : {ASSIGNMENTS_PATH}"
    )
    print(
        f"Bootstrap reps    : {args.bootstrap_reps}"
    )
    print(
        f"Seed              : {args.seed}"
    )
    print()

    ensure_output_policy(
        overwrite=args.overwrite
    )

    # ------------------------------------------------------------------
    # STEP 1
    # ------------------------------------------------------------------

    print(
        "[1/8] Validating frozen dataset and split inputs..."
    )

    canonical, assignments = (
        load_and_validate_inputs()
    )

    print(
        "      PASS — "
        f"{len(canonical)} sentence rows / "
        f"{canonical['query_key'].nunique()} queries"
    )

    # ------------------------------------------------------------------
    # STEP 2
    # ------------------------------------------------------------------

    print()
    print(
        "[2/8] Collecting and validating judge artifacts..."
    )

    frames: dict[
        str,
        pd.DataFrame,
    ] = {}

    record_counters: dict[
        str,
        dict[str, int],
    ] = {}

    for judge_id, spec in JUDGES.items():
        print(
            f"      {judge_id} ..."
        )

        predictions, counters = (
            collect_judge(
                judge_id,
                spec,
                canonical,
            )
        )

        merged = prepare_merged_frame(
            canonical,
            predictions,
        )

        frames[judge_id] = merged
        record_counters[judge_id] = (
            counters
        )

        print(
            f"      PASS — "
            f"{counters['successful_records']} "
            "successful predictions / "
            f"{counters['historical_failure_records']} "
            "historical failures / "
            f"{counters['nonjudgment_metadata_records']} "
            "metadata-event records"
        )

    total_successes = sum(
        counters[
            "successful_records"
        ]
        for counters in (
            record_counters.values()
        )
    )

    expected_successes = (
        EXPECTED_TOTAL_ROWS
        * len(JUDGES)
    )

    if total_successes != expected_successes:
        fail(
            f"Expected {expected_successes} "
            f"successful judgments, "
            f"observed {total_successes}"
        )

    print(
        f"      PASS — {total_successes} / "
        f"{expected_successes} predictions"
    )

    # ------------------------------------------------------------------
    # STEP 3
    # ------------------------------------------------------------------

    print()
    print(
        "[3/8] Computing pooled overall metrics..."
    )

    overall = (
        compute_overall_metrics(
            frames,
            bootstrap_reps=args.bootstrap_reps,
        )
    )

    print(
        f"      PASS — {len(overall)} judge summaries"
    )

    # ------------------------------------------------------------------
    # STEP 4
    # ------------------------------------------------------------------

    print()
    print(
        "[4/8] Computing fold and language metrics..."
    )

    fold_metrics = (
        compute_fold_metrics(
            frames,
            bootstrap_reps=args.bootstrap_reps,
        )
    )

    language_metrics = (
        compute_language_metrics(
            frames,
            bootstrap_reps=args.bootstrap_reps,
        )
    )

    print(
        f"      PASS — "
        f"{len(fold_metrics)} fold rows / "
        f"{len(language_metrics)} language rows"
    )

    # ------------------------------------------------------------------
    # STEP 5
    # ------------------------------------------------------------------

    print()
    print(
        "[5/8] Computing failure-conditioned metrics..."
    )

    failure_strata = (
        compute_failure_strata(
            frames,
            bootstrap_reps=args.bootstrap_reps,
        )
    )

    print(
        f"      PASS — "
        f"{len(failure_strata)} category/judge rows"
    )

    # ------------------------------------------------------------------
    # STEP 6
    # ------------------------------------------------------------------

    print()
    print(
        "[6/8] Computing descriptive pairwise judge comparisons..."
    )

    pairwise = (
        compute_pairwise_differences(
            frames,
            bootstrap_reps=args.bootstrap_reps,
        )
    )

    print(
        f"      PASS — "
        f"{len(pairwise)} judge-pair rows"
    )

    # ------------------------------------------------------------------
    # STEP 7
    # ------------------------------------------------------------------

    print()
    print(
        "[7/8] Computing operational summary and confusion table..."
    )

    operational = (
        compute_operational_summary(
            frames,
            record_counters,
        )
    )

    confusion = (
        build_query_cluster_confusion(
            frames,
            canonical,
        )
    )

    print(
        f"      PASS — "
        f"{len(confusion)} sentence rows"
    )

    # ------------------------------------------------------------------
    # STEP 8
    # ------------------------------------------------------------------

    print()
    print(
        "[8/8] Final output audit and write..."
    )

    final_output_audit(
        overall,
        fold_metrics,
        language_metrics,
        failure_strata,
        pairwise,
        operational,
        confusion,
    )

    manifest = build_analysis_manifest(
        canonical,
        assignments,
        frames,
        record_counters,
        bootstrap_reps=args.bootstrap_reps,
    )

    write_outputs(
        overall,
        fold_metrics,
        language_metrics,
        failure_strata,
        pairwise,
        operational,
        confusion,
        manifest,
    )

    print(
        "      PASS"
    )

    print()
    print(
        "=" * 78
    )
    print(
        "ANALYSIS COMPLETE"
    )
    print(
        "=" * 78
    )

    print(
        f"Output directory: {OUTPUT_ROOT}"
    )

    print()
    print(
        "Generated:"
    )

    print(
        "  baseline_overall_metrics.csv"
    )

    print(
        "  baseline_fold_metrics.csv"
    )

    print(
        "  baseline_language_metrics.csv"
    )

    print(
        "  baseline_failure_strata.csv"
    )

    print(
        "  baseline_pairwise_differences.csv"
    )

    print(
        "  baseline_operational_summary.csv"
    )

    print(
        "  baseline_query_cluster_confusion.parquet"
    )

    print(
        "  baseline_analysis_manifest.json"
    )

    print(
        "=" * 78
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )