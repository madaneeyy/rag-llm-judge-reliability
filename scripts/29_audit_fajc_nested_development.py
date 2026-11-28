"""
Experiment 2.0b — Independent audit of FAJC-RAG development/calibration data.

This script DOES NOT:
    - create or modify the FAJC partition;
    - call models or APIs;
    - use human labels to decide whether the partition is valid;
    - modify the frozen dataset or frozen split artifact.

It independently verifies:
    - frozen canonical and assignment hashes;
    - expected derived-artifact row count;
    - exactly one development/calibration row per sentence per non-test
      outer fold;
    - no outer-test query appears in its corresponding method-development
      artifact;
    - no outer-test context group appears in its corresponding
      development/calibration rows;
    - query-group and context-group integrity;
    - valid ANI/CON/NONE routing labels;
    - development/calibration partitions are non-empty;
    - manifest consistency.

Command
-------
python scripts\29_audit_fajc_nested_development.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd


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

OUTPUT_DIR = (
    PROJECT_ROOT
    / "experiments"
    / "runs"
    / "fajc_rag"
    / "development"
)

DERIVED_PATH = OUTPUT_DIR / "fajc_development_calibration.parquet"
MANIFEST_PATH = (
    OUTPUT_DIR
    / "fajc_development_calibration_manifest.json"
)

AUDIT_JSON_PATH = (
    OUTPUT_DIR
    / "fajc_development_calibration_independent_audit.json"
)

AUDIT_MD_PATH = (
    OUTPUT_DIR
    / "fajc_development_calibration_independent_audit.md"
)

EXPECTED_CANONICAL_SHA256 = (
    "8ff748cee9d31600c4ac003b014c7e36d85d083c8300650c9a1c9b7ca3853ad1"
)

EXPECTED_ASSIGNMENTS_SHA256 = (
    "a5691dcb56fc793bd6356c27ce766fdbc930456176771f20713e53ae45f39164"
)

EXPECTED_DERIVED_ROWS = 1352 * 4
EXPECTED_CANONICAL_ROWS = 1352
EXPECTED_QUERIES = 750
N_OUTER_FOLDS = 5

ALLOWED_PARTITIONS = {
    "development",
    "calibration",
}

ALLOWED_ROUTER_TARGETS = {
    "ANI",
    "CON",
    "NONE",
}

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
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        fail(f"Invalid JSON: {path}: {exc}")

    if not isinstance(value, dict):
        fail(f"JSON root must be an object: {path}")

    return value


def load_and_validate() -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, Any],
]:
    for path in (
        CANONICAL_PATH,
        ASSIGNMENTS_PATH,
        DERIVED_PATH,
        MANIFEST_PATH,
    ):
        if not path.exists():
            fail(f"Missing required artifact: {path}")

    canonical_hash = sha256_file(CANONICAL_PATH)
    assignment_hash = sha256_file(ASSIGNMENTS_PATH)
    derived_hash = sha256_file(DERIVED_PATH)

    if canonical_hash != EXPECTED_CANONICAL_SHA256:
        fail(
            "Canonical hash mismatch.\n"
            f"Expected: {EXPECTED_CANONICAL_SHA256}\n"
            f"Observed: {canonical_hash}"
        )

    if assignment_hash != EXPECTED_ASSIGNMENTS_SHA256:
        fail(
            "Assignment hash mismatch.\n"
            f"Expected: {EXPECTED_ASSIGNMENTS_SHA256}\n"
            f"Observed: {assignment_hash}"
        )

    canonical = pd.read_parquet(
        CANONICAL_PATH,
        engine="pyarrow",
    )
    assignments = pd.read_parquet(
        ASSIGNMENTS_PATH,
        engine="pyarrow",
    )
    derived = pd.read_parquet(
        DERIVED_PATH,
        engine="pyarrow",
    )
    manifest = load_json(MANIFEST_PATH)

    if len(canonical) != EXPECTED_CANONICAL_ROWS:
        fail(
            f"Expected {EXPECTED_CANONICAL_ROWS} canonical rows; "
            f"observed {len(canonical)}"
        )

    if len(assignments) != EXPECTED_QUERIES:
        fail(
            f"Expected {EXPECTED_QUERIES} assignment rows; "
            f"observed {len(assignments)}"
        )

    if len(derived) != EXPECTED_DERIVED_ROWS:
        fail(
            f"Expected {EXPECTED_DERIVED_ROWS} FAJC rows; "
            f"observed {len(derived)}"
        )

    missing = sorted(REQUIRED_COLUMNS - set(derived.columns))
    if missing:
        fail(
            "FAJC development artifact missing columns: "
            f"{missing}"
        )

    derived_hash_expected = manifest.get(
        "derived_artifact_sha256"
    )
    if derived_hash_expected != derived_hash:
        fail(
            "Derived artifact hash does not match manifest.\n"
            f"Manifest: {derived_hash_expected}\n"
            f"Observed: {derived_hash}"
        )

    if manifest.get("canonical_sha256") != canonical_hash:
        fail("Manifest canonical SHA-256 mismatch.")

    if manifest.get("assignments_sha256") != assignment_hash:
        fail("Manifest assignments SHA-256 mismatch.")

    return (
        canonical,
        assignments,
        derived,
        manifest,
    )


def normalize_keys(
    canonical: pd.DataFrame,
    assignments: pd.DataFrame,
    derived: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    frames = [
        canonical.copy(),
        assignments.copy(),
        derived.copy(),
    ]

    for frame in frames:
        frame["language"] = (
            frame["language"].astype(str).str.upper()
        )
        frame["query_id"] = frame["query_id"].astype(str)

    frames[0]["query_key"] = (
        frames[0]["language"] + "::" + frames[0]["query_id"]
    )
    frames[1]["query_key"] = (
        frames[1]["language"] + "::" + frames[1]["query_id"]
    )
    frames[2]["query_key"] = (
        frames[2]["language"] + "::" + frames[2]["query_id"]
    )

    frames[0]["sentence_id"] = frames[0][
        "sentence_id"
    ].astype(int)

    frames[1]["outer_fold"] = frames[1][
        "outer_fold"
    ].astype(int)
    frames[1]["context_group_id"] = frames[1][
        "context_group_id"
    ].astype(int)

    frames[2]["sentence_id"] = frames[2][
        "sentence_id"
    ].astype(int)
    frames[2]["outer_evaluation_fold"] = frames[2][
        "outer_evaluation_fold"
    ].astype(int)
    frames[2]["context_group_id"] = frames[2][
        "context_group_id"
    ].astype(int)
    if "inner_fold" in frames[1].columns:
        frames[1]["inner_fold"] = frames[1][
            "inner_fold"
        ].astype(int)

    return frames[0], frames[1], frames[2]


def audit(
    canonical: pd.DataFrame,
    assignments: pd.DataFrame,
    derived: pd.DataFrame,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    problems: list[str] = []

    if assignments["query_key"].duplicated().any():
        problems.append("Duplicate query_key values in assignments.")

    if canonical["query_key"].nunique() != EXPECTED_QUERIES:
        problems.append(
            f"Canonical query count is not {EXPECTED_QUERIES}."
        )

    if set(canonical["query_key"]) != set(assignments["query_key"]):
        problems.append(
            "Canonical and assignments query sets differ."
        )

    if not derived["fajc_partition"].isin(
        ALLOWED_PARTITIONS
    ).all():
        problems.append(
            "Invalid FAJC partition value detected."
        )

    if not derived["router_target"].isin(
        ALLOWED_ROUTER_TARGETS
    ).all():
        problems.append(
            "Invalid router target value detected."
        )

    expected_router_target = derived[
        "gold_fine_grained_factuality"
    ].map(
        lambda category: (
            "ANI"
            if category == "Adds new information"
            else "CON"
            if category == "Contradiction"
            else "NONE"
        )
    )

    router_target_mismatch = (
        derived["router_target"].astype(str).to_numpy()
        != expected_router_target.astype(str).to_numpy()
    )

    if router_target_mismatch.any():
        problems.append(
            "Router targets do not exactly match the locked "
            "ANI/CON/NONE mapping from gold fine-grained categories."
        )

    # Cross-check derived sentence keys against canonical.
    canonical_key_set = set(
        zip(
            canonical["language"],
            canonical["query_id"],
            canonical["sentence_id"],
        )
    )

    derived_key_set = set(
        zip(
            derived["language"],
            derived["query_id"],
            derived["sentence_id"],
        )
    )

    if not derived_key_set.issubset(canonical_key_set):
        problems.append(
            "Derived artifact contains sentence keys absent from canonical."
        )

    # Exactly four method-development views per canonical sentence.
    counts_per_sentence = (
        derived.groupby(
            [
                "language",
                "query_id",
                "sentence_id",
            ]
        )["outer_evaluation_fold"]
        .nunique()
    )

    if not (counts_per_sentence == 4).all():
        problems.append(
            "Not every canonical sentence appears in exactly four "
            "non-test outer-fold views."
        )

    duplicate_outer_keys = derived.duplicated(
        subset=[
            "language",
            "query_id",
            "sentence_id",
            "outer_evaluation_fold",
        ],
        keep=False,
    )

    if duplicate_outer_keys.any():
        problems.append(
            "Duplicate sentence/outer-fold rows in derived artifact."
        )

    fold_summaries: dict[str, Any] = {}

    assignment_columns = [
        "outer_fold",
        "context_group_id",
    ]
    if "inner_fold" in assignments.columns:
        assignment_columns.append("inner_fold")

    assignments_lookup = assignments.set_index(
        "query_key"
    )[assignment_columns]

    for outer_fold in range(N_OUTER_FOLDS):
        test_queries = set(
            assignments.loc[
                assignments["outer_fold"] == outer_fold,
                "query_key",
            ]
        )

        train_queries = set(
            assignments.loc[
                assignments["outer_fold"] != outer_fold,
                "query_key",
            ]
        )

        subset = derived[
            derived["outer_evaluation_fold"] == outer_fold
        ].copy()

        if set(subset["query_key"]) != train_queries:
            problems.append(
                f"Outer {outer_fold}: derived query set does not equal "
                "frozen outer-training query set."
            )

        if set(subset["query_key"]) & test_queries:
            problems.append(
                f"Outer {outer_fold}: an outer-test query is present "
                "in its method-development artifact."
            )

        # Frozen context groups: every method row's group must belong to the
        # corresponding outer-training group set.
        test_groups = set(
            assignments.loc[
                assignments["query_key"].isin(test_queries),
                "context_group_id",
            ]
        )

        subset_groups = set(subset["context_group_id"])

        if test_groups & subset_groups:
            problems.append(
                f"Outer {outer_fold}: outer-test context group is present "
                "in development/calibration rows."
            )

        # Every query has exactly one partition within this outer fold.
        query_partition_counts = (
            subset.groupby("query_key")["fajc_partition"]
            .nunique()
        )

        if not (query_partition_counts == 1).all():
            problems.append(
                f"Outer {outer_fold}: query appears in multiple "
                "FAJC partitions."
            )

        # Every exact context group has exactly one partition.
        group_partition_counts = (
            subset.groupby("context_group_id")["fajc_partition"]
            .nunique()
        )

        if not (group_partition_counts == 1).all():
            problems.append(
                f"Outer {outer_fold}: context group appears in multiple "
                "FAJC partitions."
            )

        development = subset[
            subset["fajc_partition"] == "development"
        ]
        calibration = subset[
            subset["fajc_partition"] == "calibration"
        ]

        if development.empty or calibration.empty:
            problems.append(
                f"Outer {outer_fold}: development/calibration is empty."
            )

        dev_queries = int(
            development["query_key"].nunique()
        )
        cal_queries = int(
            calibration["query_key"].nunique()
        )

        train_query_count = len(train_queries)
        target_calibration_queries = round(
            train_query_count * 0.25
        )

        # The preparation algorithm aims for a 25% calibration query count,
        # subject to indivisible context groups. A deviation larger than the
        # largest single context group would indicate a likely implementation
        # error rather than an unavoidable grouping constraint.
        group_sizes = (
            subset.groupby("context_group_id")["query_key"]
            .nunique()
        )
        max_group_queries = (
            int(group_sizes.max())
            if not group_sizes.empty
            else 0
        )

        calibration_deviation = abs(
            len(
                set(
                    development["query_key"]
                )
                ^ set(
                    subset[
                        subset["fajc_partition"] == "calibration"
                    ]["query_key"]
                )
            )
        )

        realized_calibration_queries = int(
            calibration["query_key"].nunique()
        )

        if abs(
            realized_calibration_queries
            - target_calibration_queries
        ) > max(
            max_group_queries,
            1,
        ):
            problems.append(
                f"Outer {outer_fold}: calibration size is too far from the "
                f"25% target; target={target_calibration_queries}, "
                f"observed={realized_calibration_queries}, "
                f"max_group={max_group_queries}."
            )

        fold_summaries[str(outer_fold)] = {
            "outer_test_queries": len(test_queries),
            "outer_train_queries": train_query_count,
            "outer_test_sentences": int(
                assignments.loc[
                    assignments["outer_fold"] == outer_fold,
                    "n_sentence_rows",
                ].sum()
            ),
            "method_rows": int(len(subset)),
            "development_queries": dev_queries,
            "calibration_queries": cal_queries,
            "development_sentences": int(len(development)),
            "calibration_sentences": int(len(calibration)),
            "development_query_share": (
                dev_queries / train_query_count
            ),
            "calibration_query_share": (
                cal_queries / train_query_count
            ),
            "outer_test_query_overlap": len(
                set(subset["query_key"]) & test_queries
            ),
            "outer_test_context_group_overlap": len(
                subset_groups & test_groups
            ),
            "router_target_counts": {
                key: int(
                    (subset["router_target"] == key).sum()
                )
                for key in sorted(ALLOWED_ROUTER_TARGETS)
            },
        }

    # Verify that structural metadata agrees with the frozen assignments.
    mismatches = 0

    for row in derived[
        [
            "query_key",
            "context_group_id",
        ]
    ].drop_duplicates().itertuples(index=False):
        expected = assignments_lookup.loc[row.query_key]

        if int(row.context_group_id) != int(
            expected["context_group_id"]
        ):
            mismatches += 1

    if mismatches:
        problems.append(
            f"{mismatches} derived structural metadata mismatches "
            "against frozen assignments."
        )

    # The outer-evaluation fold itself must never equal the frozen query's
    # outer test fold.
    fold_join = derived.merge(
        assignments[
            [
                "query_key",
                "outer_fold",
            ]
        ],
        on="query_key",
        how="left",
        validate="many_to_one",
        suffixes=("_derived", "_frozen"),
    )

    if (
        fold_join["outer_evaluation_fold"]
        == fold_join["outer_fold"]
    ).any():
        problems.append(
            "A derived row has outer_evaluation_fold equal to the query's "
            "frozen outer test fold."
        )

    status = "PASS" if not problems else "FAIL"

    return {
        "status": status,
        "experiment_id": "EXP2_FAJC_PREP_0_1B",
        "canonical_sha256": sha256_file(CANONICAL_PATH),
        "assignments_sha256": sha256_file(ASSIGNMENTS_PATH),
        "derived_artifact_sha256": sha256_file(DERIVED_PATH),
        "derived_rows": int(len(derived)),
        "problems": problems,
        "outer_folds": fold_summaries,
        "model_calls_made": False,
        "api_calls_made": False,
        "raw_artifacts_modified": False,
        "gold_labels_used_for_partition_assignment": False,
        "gold_labels_present_in_development_artifact": True,
        "note": (
            "Gold labels are intentionally retained in the development/"
            "calibration artifact because they are permitted for method "
            "development. They must never be used from the corresponding "
            "outer-test fold."
        ),
        "manifest_status": manifest.get("status"),
        "frozen_inner_fold_present": "inner_fold" in assignments.columns,
        "frozen_inner_fold_used_for_fajc_partitioning": False,
    }


def write_audit(result: dict[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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
        "# FAJC-RAG Development/Calibration Independent Audit",
        "",
        f"- Status: **{result['status']}**",
        f"- Derived rows: **{result['derived_rows']}**",
        f"- Derived SHA-256: `{result['derived_artifact_sha256']}`",
        "",
        "## Outer-fold leakage checks",
        "",
        "| Outer fold | Train queries | Dev queries | Cal queries | "
        "Outer-test query overlap | Outer-test group overlap |",
        "|---:|---:|---:|---:|---:|---:|",
    ]

    for outer_fold, summary in result[
        "outer_folds"
    ].items():
        lines.append(
            f"| {outer_fold} | "
            f"{summary['outer_train_queries']} | "
            f"{summary['development_queries']} | "
            f"{summary['calibration_queries']} | "
            f"{summary['outer_test_query_overlap']} | "
            f"{summary['outer_test_context_group_overlap']} |"
        )

    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- The FAJC development artifact contains human labels by design.",
            "- Those labels are for method development/calibration only.",
            "- The corresponding outer-test labels are absent from each "
              "outer-fold method-development view.",
            "- Exact-context connected-component groups are kept intact.",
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
            lines.append(f"- {problem}")

    AUDIT_MD_PATH.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    try:
        print("=" * 78)
        print("FAJC-RAG DEVELOPMENT/CALIBRATION INDEPENDENT AUDIT")
        print("=" * 78)

        (
            canonical,
            assignments,
            derived,
            manifest,
        ) = load_and_validate()

        canonical, assignments, derived = normalize_keys(
            canonical,
            assignments,
            derived,
        )

        result = audit(
            canonical,
            assignments,
            derived,
            manifest,
        )

        write_audit(result)

        if result["status"] != "PASS":
            print("AUDIT FAILED")
            for problem in result["problems"]:
                print(f" - {problem}")
            return 1

        print("PASS")
        print(
            f"Derived rows : {result['derived_rows']}"
        )
        print(
            f"SHA-256      : {result['derived_artifact_sha256']}"
        )
        print(
            f"Audit JSON   : {AUDIT_JSON_PATH}"
        )
        print(
            f"Audit MD     : {AUDIT_MD_PATH}"
        )
        print("=" * 78)
        return 0

    except Exception as exc:
        print("=" * 78)
        print("FAJC-RAG INDEPENDENT AUDIT FAILED")
        print("=" * 78)
        print(str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
