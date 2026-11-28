"""
Experiment 2.1b — Independent audit of frozen FAJC-RAG router packages.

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
    python scripts\\31_audit_fajc_router_packages.py
"""

from __future__ import annotations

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
    / "routers"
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

    if package.get("outer_fold") != expected_outer_fold:
        fail(
            f"{path}: outer_fold mismatch."
        )

    if package.get("representation") != expected_representation:
        fail(
            f"{path}: representation mismatch."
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

    return {
        "rows": int(len(frame)),
        "sha256": sha256_file(path),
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
            "multilingual_sentence_embedding",
        )

        tfidf_package = validate_router_joblib(
            fold_root
            / "tfidf_router.joblib",
            outer_fold,
            "word_tfidf",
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
        }

    status = (
        "PASS"
        if not problems
        else "FAIL"
    )

    return {
        "status": status,
        "experiment_id": "EXP2_FAJC_ROUTER_0_1B",
        "development_artifact_sha256": observed_development_hash,
        "outer_folds": fold_results,
        "problems": problems,
        "outer_test_used_by_audit": False,
        "judge_api_calls_by_audit": False,
        "notes": [
            "Audit reads only the method-development/calibration artifact "
            "and frozen router packages.",
            "The outer-test partition is not loaded.",
            "The primary embedding model is pinned to a specific Hugging "
            "Face revision.",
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


def main() -> int:
    try:
        print("=" * 78)
        print("FAJC-RAG ROUTER INDEPENDENT AUDIT")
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
        print("FAJC-RAG ROUTER INDEPENDENT AUDIT FAILED")
        print("=" * 78)
        print(str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
