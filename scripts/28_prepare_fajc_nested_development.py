"""
Experiment 2.0 — Prepare leakage-safe FAJC-RAG development/calibration data.

Purpose
-------
Derive method-development partitions for FAJC-RAG from the already-frozen
MEMERAG-EXT canonical dataset and frozen outer-fold assignments.

This script DOES NOT:
    - call any model or API;
    - modify the frozen dataset;
    - modify the frozen outer/inner split artifact;
    - tune a router, threshold, prompt, or model;
    - use outer-test labels for method development.

For each locked outer fold:
    - outer test queries are excluded completely;
    - the remaining outer-training queries are split deterministically into:
        * ~75% FAJC development
        * ~25% FAJC calibration
    - assignment is query-grouped and exact-context-grouped using the already
      frozen context_group_id;
    - assignment uses only structural information:
        query counts, sentence counts, language counts, and context groups.

Router target:
    Adds new information -> ANI
    Contradiction        -> CON
    everything else      -> NONE

Important:
    Gold labels ARE retained in the development/calibration artifact because
    those labels are permitted for method development. They are explicitly
    never used to construct the split.

The artifact is an intermediate development resource. Any training or
threshold selection must still be performed separately for each outer fold
using that outer fold's development/calibration rows only.

Outputs
-------
experiments/runs/fajc_rag/development/
    fajc_development_calibration.parquet
    fajc_development_calibration_manifest.json
    outer_fold_0_summary.json ... outer_fold_4_summary.json

Command
-------
python scripts\28_prepare_fajc_nested_development.py
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import pandas as pd


# ============================================================================
# 1. LOCKED PATHS / CONSTANTS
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

OUTPUT_DIR = (
    PROJECT_ROOT
    / "experiments"
    / "runs"
    / "fajc_rag"
    / "development"
)

COMBINED_OUTPUT_PATH = (
    OUTPUT_DIR
    / "fajc_development_calibration.parquet"
)

MANIFEST_PATH = (
    OUTPUT_DIR
    / "fajc_development_calibration_manifest.json"
)

SEED = 42
N_OUTER_FOLDS = 5

EXPECTED_CANONICAL_ROWS = 1352
EXPECTED_QUERIES = 750

EXPECTED_CANONICAL_SHA256 = (
    "8ff748cee9d31600c4ac003b014c7e36d85d083c8300650c9a1c9b7ca3853ad1"
)

EXPECTED_ASSIGNMENTS_SHA256 = (
    "a5691dcb56fc793bd6356c27ce766fdbc930456176771f20713e53ae45f39164"
)

LANGUAGES = ["DE", "EN", "ES", "FR", "HI"]

PRIMARY_FAILURE_CATEGORIES = {
    "Adds new information",
    "Contradiction",
}

ROUTER_TARGETS = {
    "Adds new information": "ANI",
    "Contradiction": "CON",
}

LOCKED_SUPPORTED_CONTROLS = {
    "Direct paraphrase",
    "Logical conclusion",
}

FORBIDDEN_GOLD_COLUMNS_IN_STRUCTURAL_INPUTS = {
    "gold_factuality",
    "gold_relevance",
    "gold_fine_grained_factuality",
}

REQUIRED_CANONICAL_COLUMNS = {
    "language",
    "query_id",
    "sentence_id",
    "query",
    "context_json",
    "sentence",
    "gold_factuality",
    "gold_fine_grained_factuality",
}

REQUIRED_ASSIGNMENT_COLUMNS = {
    "language",
    "query_id",
    "query_key",
    "n_sentence_rows",
    "context_group_id",
    "outer_fold",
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


def stable_hash(text: str, seed: int) -> int:
    payload = f"{seed}\n{text}".encode("utf-8")
    return int.from_bytes(
        hashlib.sha256(payload).digest()[:8],
        "big",
        signed=False,
    )


def parse_context(value: Any, query_key: str) -> list[str]:
    if not isinstance(value, str):
        fail(
            f"context_json must be a string for {query_key}; "
            f"observed {type(value).__name__}"
        )

    try:
        context = json.loads(value)
    except json.JSONDecodeError as exc:
        fail(f"Invalid context_json for {query_key}: {exc}")

    if not isinstance(context, list) or not context:
        fail(f"context_json must be a non-empty list for {query_key}")

    texts: list[str] = []

    for index, entry in enumerate(context):
        if not isinstance(entry, dict) or set(entry.keys()) != {"text"}:
            fail(
                f"Unexpected context schema for {query_key}, "
                f"entry {index}"
            )

        text = entry["text"]

        if not isinstance(text, str) or not text.strip():
            fail(
                f"Invalid context text for {query_key}, entry {index}"
            )

        texts.append(text.strip())

    return texts


def build_router_target(category: str) -> str:
    if category in ROUTER_TARGETS:
        return ROUTER_TARGETS[category]

    return "NONE"


def build_router_input(
    question: str,
    context_texts: list[str],
    candidate_sentence: str,
) -> str:
    """
    Deterministic, lossless router input representation.

    No LLM summary is created here. This avoids introducing another model
    dependency before the routing representation is formally evaluated.
    """
    parts = [
        "QUESTION",
        question.strip(),
        "",
        "CONTEXT",
    ]

    for index, passage in enumerate(context_texts, start=1):
        parts.extend(
            [
                f"[Passage {index}]",
                passage.strip(),
                "",
            ]
        )

    parts.extend(
        [
            "CANDIDATE ANSWER SENTENCE",
            candidate_sentence.strip(),
        ]
    )

    return "\n".join(parts)


# ============================================================================
# 3. INPUT VALIDATION
# ============================================================================

def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    for path in (CANONICAL_PATH, ASSIGNMENTS_PATH):
        if not path.exists():
            fail(f"Missing required input: {path}")

    observed_canonical_hash = sha256_file(CANONICAL_PATH)
    if observed_canonical_hash != EXPECTED_CANONICAL_SHA256:
        fail(
            "Canonical SHA-256 mismatch.\n"
            f"Expected: {EXPECTED_CANONICAL_SHA256}\n"
            f"Observed: {observed_canonical_hash}"
        )

    observed_assignments_hash = sha256_file(ASSIGNMENTS_PATH)
    if observed_assignments_hash != EXPECTED_ASSIGNMENTS_SHA256:
        fail(
            "Assignments SHA-256 mismatch.\n"
            f"Expected: {EXPECTED_ASSIGNMENTS_SHA256}\n"
            f"Observed: {observed_assignments_hash}"
        )

    canonical = pd.read_parquet(CANONICAL_PATH, engine="pyarrow")
    assignments = pd.read_parquet(ASSIGNMENTS_PATH, engine="pyarrow")

    if len(canonical) != EXPECTED_CANONICAL_ROWS:
        fail(
            f"Expected {EXPECTED_CANONICAL_ROWS} canonical rows; "
            f"observed {len(canonical)}"
        )

    if len(assignments) != EXPECTED_QUERIES:
        fail(
            f"Expected {EXPECTED_QUERIES} assignments; "
            f"observed {len(assignments)}"
        )

    # The FAJC partition is independent of any older/frozen inner_fold column.
    # Some frozen assignment artifacts contain it and some do not; it is
    # therefore optional and never used to choose development/calibration rows.

    missing_canonical = sorted(
        REQUIRED_CANONICAL_COLUMNS - set(canonical.columns)
    )
    if missing_canonical:
        fail(
            "Canonical dataset missing columns: "
            f"{missing_canonical}"
        )

    missing_assignments = sorted(
        REQUIRED_ASSIGNMENT_COLUMNS - set(assignments.columns)
    )
    if missing_assignments:
        fail(
            "Assignment artifact missing columns: "
            f"{missing_assignments}"
        )

    assignments = assignments.copy()
    canonical = canonical.copy()

    canonical["language"] = (
        canonical["language"].astype(str).str.upper()
    )
    canonical["query_id"] = canonical["query_id"].astype(str)
    canonical["sentence_id"] = canonical["sentence_id"].astype(int)

    assignments["language"] = (
        assignments["language"].astype(str).str.upper()
    )
    assignments["query_id"] = assignments["query_id"].astype(str)
    assignments["outer_fold"] = assignments["outer_fold"].astype(int)
    assignments["context_group_id"] = (
        assignments["context_group_id"].astype(int)
    )

    if "inner_fold" in assignments.columns:
        assignments["inner_fold"] = assignments["inner_fold"].astype(int)
        if not assignments["inner_fold"].isin(range(5)).all():
            fail(
                "Optional frozen inner_fold column contains values outside 0..4."
            )

    canonical["query_key"] = (
        canonical["language"] + "::" + canonical["query_id"]
    )
    assignments["query_key"] = (
        assignments["language"] + "::" + assignments["query_id"]
    )

    if assignments["query_key"].duplicated().any():
        fail("Duplicate query_key values in frozen assignments.")

    if canonical["query_key"].nunique() != EXPECTED_QUERIES:
        fail(
            "Canonical dataset does not contain exactly "
            f"{EXPECTED_QUERIES} unique queries."
        )

    if set(canonical["query_key"]) != set(assignments["query_key"]):
        fail("Canonical and assignment query sets do not match.")

    if sorted(assignments["outer_fold"].unique().tolist()) != list(
        range(N_OUTER_FOLDS)
    ):
        fail("Frozen assignments do not contain exactly outer folds 0..4.")

    # Confirm the frozen assignment artifact itself still has no gold columns.
    forbidden_assignment_columns = sorted(
        FORBIDDEN_GOLD_COLUMNS_IN_STRUCTURAL_INPUTS.intersection(
            assignments.columns
        )
    )
    if forbidden_assignment_columns:
        fail(
            "Gold-derived columns are present in frozen assignments: "
            f"{forbidden_assignment_columns}"
        )

    # Attach frozen structural assignment fields to every sentence row.
    assignment_lookup = assignments[
        [
            "query_key",
            "context_group_id",
            "outer_fold",
        ]
    ]

    canonical = canonical.merge(
        assignment_lookup,
        on="query_key",
        how="left",
        validate="many_to_one",
    )

    if canonical["outer_fold"].isna().any():
        fail("Some canonical rows did not receive an outer_fold.")

    if canonical["context_group_id"].isna().any():
        fail("Some canonical rows did not receive a context_group_id.")

    canonical["outer_fold"] = canonical["outer_fold"].astype(int)
    canonical["context_group_id"] = (
        canonical["context_group_id"].astype(int)
    )

    return canonical, assignments


# ============================================================================
# 4. DETERMINISTIC 75/25 DEVELOPMENT-CALIBRATION SPLIT
# ============================================================================

def build_group_table(
    outer_train_queries: pd.DataFrame,
) -> pd.DataFrame:
    """
    One row per already-frozen context group.

    The split is performed at this level so that queries in one exact-context
    connected component stay together. No gold fields are used.
    """
    grouped = (
        outer_train_queries.groupby(
            "context_group_id",
            sort=True,
        )
        .agg(
            n_queries=("query_key", "nunique"),
            n_sentences=("n_sentence_rows", "sum"),
            DE=("DE", "sum"),
            EN=("EN", "sum"),
            ES=("ES", "sum"),
            FR=("FR", "sum"),
            HI=("HI", "sum"),
        )
        .reset_index()
    )

    grouped["priority_hash"] = grouped["context_group_id"].map(
        lambda x: stable_hash(
            f"FAJC_DEV_CAL|{int(x)}",
            SEED,
        )
    )

    return grouped.sort_values(
        ["n_queries", "n_sentences", "priority_hash"],
        ascending=[False, False, True],
        kind="mergesort",
    ).reset_index(drop=True)


def partition_distance(
    n_queries: int,
    n_sentences: int,
    language_counts: dict[str, int],
    target_queries: float,
    target_sentences: float,
    target_language_queries: dict[str, float],
) -> float:
    """
    Structural distance from the desired calibration target.

    Lower is better. The objective is intentionally based only on quantities
    that are available without using any human gold labels.
    """
    query_scale = max(target_queries, 1.0)
    sentence_scale = max(target_sentences, 1.0)

    score = 1000.0 * (
        (n_queries - target_queries) / query_scale
    ) ** 2

    score += 100.0 * (
        (n_sentences - target_sentences) / sentence_scale
    ) ** 2

    for language in LANGUAGES:
        target = max(target_language_queries[language], 1.0)
        score += 100.0 * (
            (language_counts[language] - target) / target
        ) ** 2

    return score


def assign_calibration_groups(
    groups: pd.DataFrame,
    total_queries: int,
    total_sentences: int,
) -> dict[int, str]:
    """
    Deterministically assign frozen context groups to development or
    calibration.

    Target:
        calibration ~= 25% of outer-training queries

    The algorithm greedily adds whole context groups while minimizing the
    structural distance to the target. It never splits a context group.
    Exact 25% is attempted when possible; when no remaining whole group can
    fit the query target exactly, the smallest structurally closest overshoot
    is selected. The realized size is recorded rather than silently treated
    as exact.

    Crucially, this function uses only:
        - context-group size,
        - sentence-row count,
        - language composition,
        - deterministic hashes.

    It never reads or uses a gold label.
    """
    if groups.empty:
        fail("Cannot partition an empty group table.")

    target_queries = total_queries * 0.25
    target_sentences = total_sentences * 0.25

    target_language_queries = {
        language: int(groups[language].sum()) * 0.25
        for language in LANGUAGES
    }

    unassigned = groups.to_dict("records")

    calibration_ids: set[int] = set()
    calibration_queries = 0
    calibration_sentences = 0
    calibration_languages = {
        language: 0
        for language in LANGUAGES
    }

    # Greedy fill until the query target is reached. Prefer candidates that do
    # not overshoot. Among candidates, select the one producing the smallest
    # structural distance to the target, with deterministic tie-breaks.
    while calibration_queries < target_queries:
        fitting = [
            row
            for row in unassigned
            if calibration_queries + int(row["n_queries"])
            <= target_queries
        ]

        candidates = fitting if fitting else unassigned

        if not candidates:
            break

        scored: list[tuple[float, int, int, int, dict[str, Any]]] = []

        for row in candidates:
            candidate_queries = (
                calibration_queries + int(row["n_queries"])
            )
            candidate_sentences = (
                calibration_sentences + int(row["n_sentences"])
            )
            candidate_languages = {
                language: (
                    calibration_languages[language]
                    + int(row[language])
                )
                for language in LANGUAGES
            }

            score = partition_distance(
                n_queries=candidate_queries,
                n_sentences=candidate_sentences,
                language_counts=candidate_languages,
                target_queries=target_queries,
                target_sentences=target_sentences,
                target_language_queries=target_language_queries,
            )

            # Prefer an exact/under-target query count whenever structural
            # distance is comparable. Deterministic ordering follows.
            overshoot = int(
                candidate_queries > target_queries
            )
            scored.append(
                (
                    score,
                    overshoot,
                    abs(
                        int(candidate_queries - round(target_queries))
                    ),
                    int(row["priority_hash"]),
                    row,
                )
            )

        _, _, _, _, chosen = min(
            scored,
            key=lambda item: (
                item[0],
                item[1],
                item[2],
                item[3],
            ),
        )

        group_id = int(chosen["context_group_id"])
        calibration_ids.add(group_id)

        calibration_queries += int(chosen["n_queries"])
        calibration_sentences += int(chosen["n_sentences"])

        for language in LANGUAGES:
            calibration_languages[language] += int(
                chosen[language]
            )

        unassigned = [
            row
            for row in unassigned
            if int(row["context_group_id"]) != group_id
        ]

        # Safety guard: a single giant group larger than the target must end
        # the loop after being selected once.
        if calibration_queries >= target_queries:
            break

    if not calibration_ids:
        fail(
            "Deterministic development/calibration assignment selected "
            "no calibration context groups."
        )

    development_ids = {
        int(row["context_group_id"])
        for row in unassigned
    }

    if not development_ids:
        fail(
            "Deterministic development/calibration assignment consumed every "
            "context group; development partition would be empty."
        )

    if calibration_ids & development_ids:
        fail(
            "A context group was assigned to both development and calibration."
        )

    assignment: dict[int, str] = {
        group_id: "calibration"
        for group_id in calibration_ids
    }
    assignment.update(
        {
            group_id: "development"
            for group_id in development_ids
        }
    )

    if set(assignment.values()) != {
        "development",
        "calibration",
    }:
        fail(
            "The deterministic development/calibration assignment "
            "did not produce both partitions."
        )

    # Exact accounting against the input group table.
    selected = groups[
        groups["context_group_id"].isin(calibration_ids)
    ]

    observed_queries = int(selected["n_queries"].sum())
    observed_sentences = int(selected["n_sentences"].sum())

    if observed_queries != calibration_queries:
        fail(
            "Calibration query accounting mismatch during assignment."
        )

    if observed_sentences != calibration_sentences:
        fail(
            "Calibration sentence accounting mismatch during assignment."
        )

    return assignment


# ============================================================================
# 5. BUILD QUERY-LEVEL STRUCTURAL TABLE
# ============================================================================

def build_query_structural_table(
    canonical: pd.DataFrame,
    assignments: pd.DataFrame,
) -> pd.DataFrame:
    """
    Construct one structural row per frozen query.

    The FAJC development/calibration partition is newly constructed from
    the outer-training queries. The previously generated frozen inner_fold,
    when present in the assignment artifact, is treated as audit metadata
    only and does not determine the FAJC development/calibration split.
    """
    query_frame = (
        canonical.groupby(
            [
                "language",
                "query_id",
                "query_key",
                "context_group_id",
                "outer_fold",
            ],
            sort=True,
        )
        .agg(
            n_sentence_rows=("sentence_id", "count"),
        )
        .reset_index()
    )

    for language in LANGUAGES:
        query_frame[language] = (
            query_frame["language"] == language
        ).astype(int)

    if query_frame["query_key"].duplicated().any():
        fail(
            "Query structural table contains duplicate query_key values."
        )

    assignment_keys = set(assignments["query_key"])
    structural_keys = set(query_frame["query_key"])

    if structural_keys != assignment_keys:
        fail(
            "Query structural table and frozen assignments have different "
            "query_key sets."
        )

    return query_frame


# ============================================================================
# 6. PREPARE ALL OUTER-FOLD DEVELOPMENT / CALIBRATION ROWS
# ============================================================================

def prepare_rows(
    canonical: pd.DataFrame,
    assignments: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    query_structural = build_query_structural_table(
        canonical,
        assignments,
    )

    all_rows: list[pd.DataFrame] = []
    outer_summaries: dict[str, Any] = {}

    for outer_fold in range(N_OUTER_FOLDS):
        outer_train_queries = query_structural[
            query_structural["outer_fold"] != outer_fold
        ].copy()

        outer_test_queries = query_structural[
            query_structural["outer_fold"] == outer_fold
        ].copy()

        if outer_train_queries.empty or outer_test_queries.empty:
            fail(
                f"Outer fold {outer_fold} has empty train or test queries."
            )

        groups = build_group_table(outer_train_queries)

        group_assignment = assign_calibration_groups(
            groups=groups,
            total_queries=len(outer_train_queries),
            total_sentences=int(
                outer_train_queries["n_sentence_rows"].sum()
            ),
        )

        outer_train_queries["fajc_partition"] = (
            outer_train_queries["context_group_id"]
            .map(group_assignment)
        )

        if outer_train_queries["fajc_partition"].isna().any():
            fail(
                f"Outer fold {outer_fold}: some training queries "
                "have no FAJC partition."
            )

        if set(
            outer_train_queries["fajc_partition"].unique()
        ) != {"development", "calibration"}:
            fail(
                f"Outer fold {outer_fold}: both development and calibration "
                "partitions are required."
            )

        # Leakage checks at query level and exact-context-group level.
        test_keys = set(outer_test_queries["query_key"])
        method_keys = set(outer_train_queries["query_key"])

        if test_keys & method_keys:
            fail(
                f"Outer fold {outer_fold}: outer-test query leaked into "
                "method-development pool."
            )

        test_groups = set(
            outer_test_queries["context_group_id"]
        )
        method_groups = set(
            outer_train_queries["context_group_id"]
        )

        if test_groups & method_groups:
            # This would violate the frozen context-group isolation.
            fail(
                f"Outer fold {outer_fold}: outer-test context group appears "
                "in method-development pool."
            )

        rows = canonical[
            canonical["outer_fold"] != outer_fold
        ].copy()

        rows = rows.merge(
            outer_train_queries[
                [
                    "query_key",
                    "fajc_partition",
                ]
            ],
            on="query_key",
            how="left",
            validate="many_to_one",
        )

        if rows["fajc_partition"].isna().any():
            fail(
                f"Outer fold {outer_fold}: some outer-training sentence rows "
                "have no FAJC partition."
            )

        rows["outer_test_excluded"] = True
        rows["outer_evaluation_fold"] = outer_fold

        # Verify partition integrity at sentence level.
        expected_train_rows = int(
            (canonical["outer_fold"] != outer_fold).sum()
        )

        if len(rows) != expected_train_rows:
            fail(
                f"Outer fold {outer_fold}: expected "
                f"{expected_train_rows} development/calibration rows; "
                f"observed {len(rows)}"
            )

        # Router label is derived from the frozen human fine-grained category.
        rows["router_target"] = rows[
            "gold_fine_grained_factuality"
        ].map(build_router_target)

        if rows["router_target"].isna().any():
            fail(
                f"Outer fold {outer_fold}: missing router_target."
            )

        # Deterministic text representation for later embedding/TFiDF stages.
        router_inputs: list[str] = []

        for row in rows.itertuples(index=False):
            context_texts = parse_context(
                row.context_json,
                row.query_key,
            )

            router_inputs.append(
                build_router_input(
                    question=str(row.query),
                    context_texts=context_texts,
                    candidate_sentence=str(row.sentence),
                )
            )

        rows["router_input_text"] = router_inputs

        # Keep the output narrow enough to avoid carrying unnecessary raw fields.
        required_output_columns = {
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
        missing_output_columns = sorted(
            required_output_columns - set(rows.columns)
        )
        if missing_output_columns:
            fail(
                f"Outer fold {outer_fold}: missing required FAJC output columns: "
                f"{missing_output_columns}"
            )

        keep_columns = [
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
        ]

        rows = rows[keep_columns].copy()

        all_rows.append(rows)

        dev_rows = rows[
            rows["fajc_partition"] == "development"
        ]
        cal_rows = rows[
            rows["fajc_partition"] == "calibration"
        ]

        outer_summaries[str(outer_fold)] = {
            "outer_test_queries": int(len(outer_test_queries)),
            "outer_test_sentences": int(
                outer_test_queries["n_sentence_rows"].sum()
            ),
            "outer_train_queries": int(len(outer_train_queries)),
            "outer_train_sentences": int(
                outer_train_queries["n_sentence_rows"].sum()
            ),
            "development_queries": int(
                outer_train_queries.loc[
                    outer_train_queries["fajc_partition"] == "development",
                    "query_key",
                ].nunique()
            ),
            "development_sentences": int(len(dev_rows)),
            "calibration_queries": int(
                outer_train_queries.loc[
                    outer_train_queries["fajc_partition"] == "calibration",
                    "query_key",
                ].nunique()
            ),
            "calibration_sentences": int(len(cal_rows)),
            "development_share_of_outer_train_queries": float(
                outer_train_queries[
                    "fajc_partition"
                ].eq("development").mean()
            ),
            "calibration_share_of_outer_train_queries": float(
                outer_train_queries[
                    "fajc_partition"
                ].eq("calibration").mean()
            ),
            "calibration_query_target": int(
                round(len(outer_train_queries) * 0.25)
            ),
            "calibration_query_target_error": int(
                outer_train_queries.loc[
                    outer_train_queries["fajc_partition"] == "calibration",
                    "query_key",
                ].nunique()
                - round(len(outer_train_queries) * 0.25)
            ),
            "outer_test_query_overlap_with_method_rows": 0,
            "outer_test_context_group_overlap_with_method_rows": 0,
        }

    combined = pd.concat(
        all_rows,
        axis=0,
        ignore_index=True,
    )

    # 4 outer-training views of each canonical sentence.
    expected_rows = EXPECTED_CANONICAL_ROWS * (N_OUTER_FOLDS - 1)

    if len(combined) != expected_rows:
        fail(
            f"Expected {expected_rows} FAJC development/calibration rows; "
            f"observed {len(combined)}"
        )

    # Each sentence must appear exactly once for each outer fold in which it is
    # not the test observation.
    duplicate_key = combined.duplicated(
        subset=[
            "language",
            "query_id",
            "sentence_id",
            "outer_evaluation_fold",
        ],
        keep=False,
    )

    if duplicate_key.any():
        fail(
            "Duplicate sentence/outer-fold rows found in FAJC artifact."
        )

    if combined["gold_factuality"].isna().any():
        fail("Missing gold_factuality in development artifact.")

    if combined["router_target"].isna().any():
        fail("Missing router_target in development artifact.")

    router_values = set(combined["router_target"].unique())
    if router_values != {"ANI", "CON", "NONE"}:
        fail(
            "Router target values are incorrect. "
            f"Observed: {sorted(router_values)}"
        )

    # No outer test row may appear for its corresponding evaluation fold.
    # The artifact intentionally contains labels for method development, but
    # its partition field must always be development/calibration.
    if not combined["fajc_partition"].isin(
        ["development", "calibration"]
    ).all():
        fail("Invalid FAJC partition encountered.")

    return combined, outer_summaries


# ============================================================================
# 7. MANIFEST + OUTPUT
# ============================================================================

def manifest_payload(
    canonical_hash: str,
    assignments_hash: str,
    combined: pd.DataFrame,
    outer_summaries: dict[str, Any],
) -> dict[str, Any]:
    return {
        "experiment_id": "EXP2_FAJC_PREP_0_1",
        "status": "PASS",
        "seed": SEED,
        "dataset": "MEMERAG-EXT",
        "canonical_sha256": canonical_hash,
        "assignments_sha256": assignments_hash,
        "canonical_rows": EXPECTED_CANONICAL_ROWS,
        "canonical_queries": EXPECTED_QUERIES,
        "outer_folds": N_OUTER_FOLDS,
        "derived_artifact_rows": int(len(combined)),
        "router_target_definition": {
            "ANI": "Adds new information",
            "CON": "Contradiction",
            "NONE": "All other fine-grained categories",
        },
        "target_split": {
            "development_query_share": 0.75,
            "calibration_query_share": 0.25,
            "actual_share_is_group_constrained": True,
            "selection": "deterministic greedy structural-distance minimization over whole context groups",
            "exact_target_attempted": True,
            "gold_labels_used_for_selection": False,
        },
        "split_inputs": {
            "uses_gold_labels_for_partitioning": False,
            "uses_outer_test_rows": False,
            "uses_outer_test_labels": False,
            "uses_existing_frozen_inner_fold_for_partitioning": False,
            "uses_existing_context_group_id": True,
        },
        "methodology": {
            "primary_group": "language + query_id",
            "additional_isolation": (
                "frozen exact-context connected-component group"
            ),
            "router_input": (
                "question + full supplied context + candidate sentence; "
                "no LLM-generated summary at this preparation stage"
            ),
            "frozen_inner_fold_column_optional": (
                "The existing assignment artifact's inner_fold column is "
                "ignored for FAJC partitioning when present; it is not required "
                "for this preparation step."
            ),
        },
        "outer_fold_summaries": outer_summaries,
        "scientific_prohibition": (
            "A model, threshold, prompt, feature representation, or routing "
            "policy must not be selected using rows associated with the "
            "corresponding outer test fold."
        ),
        "raw_artifacts_modified": False,
        "api_calls_made": False,
        "model_calls_made": False,
    }


def write_outputs(
    combined: pd.DataFrame,
    manifest: dict[str, Any],
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    temp_path = COMBINED_OUTPUT_PATH.with_suffix(".tmp.parquet")
    combined.to_parquet(
        temp_path,
        engine="pyarrow",
        index=False,
    )

    digest = sha256_file(temp_path)

    if COMBINED_OUTPUT_PATH.exists():
        existing_digest = sha256_file(COMBINED_OUTPUT_PATH)
        if existing_digest != digest:
            temp_path.unlink()
            fail(
                "Existing FAJC development artifact differs from the "
                "deterministic rebuild.\n"
                f"Existing: {existing_digest}\n"
                f"New:      {digest}"
            )
        temp_path.unlink()
    else:
        os.replace(temp_path, COMBINED_OUTPUT_PATH)

    manifest["derived_artifact_sha256"] = digest
    manifest["derived_artifact_path"] = str(
        COMBINED_OUTPUT_PATH
    )

    serialized = (
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )

    if MANIFEST_PATH.exists():
        existing = json.loads(
            MANIFEST_PATH.read_text(encoding="utf-8")
        )
        if existing != manifest:
            fail(
                "Existing FAJC development manifest differs from "
                "deterministic rebuild."
            )
    else:
        MANIFEST_PATH.write_text(
            serialized,
            encoding="utf-8",
        )

    for outer_fold, summary in manifest[
        "outer_fold_summaries"
    ].items():
        path = OUTPUT_DIR / f"outer_fold_{outer_fold}_summary.json"
        content = (
            json.dumps(
                summary,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )

        if path.exists():
            existing = json.loads(
                path.read_text(encoding="utf-8")
            )
            if existing != summary:
                fail(
                    f"Existing fold summary differs: {path}"
                )
        else:
            path.write_text(
                content,
                encoding="utf-8",
            )


# ============================================================================
# 8. MAIN
# ============================================================================

def main() -> int:
    try:
        ensure_project_root()

        print("=" * 78)
        print("FAJC-RAG NESTED DEVELOPMENT/CALIBRATION PREPARATION")
        print("=" * 78)
        print(f"Project root : {PROJECT_ROOT}")
        print(f"Canonical    : {CANONICAL_PATH}")
        print(f"Assignments  : {ASSIGNMENTS_PATH}")
        print("Model/API calls: NONE")
        print()

        canonical, assignments = load_inputs()

        canonical_hash = sha256_file(CANONICAL_PATH)
        assignments_hash = sha256_file(ASSIGNMENTS_PATH)

        print("[1/3] Frozen inputs validated...")
        print(
            f"      PASS — {len(canonical)} sentence rows / "
            f"{canonical['query_key'].nunique()} queries"
        )

        combined, outer_summaries = prepare_rows(
            canonical,
            assignments,
        )

        print("[2/3] FAJC partitions prepared...")
        for outer_fold in range(N_OUTER_FOLDS):
            summary = outer_summaries[str(outer_fold)]
            print(
                f"      Outer {outer_fold}: "
                f"dev={summary['development_queries']}q/"
                f"{summary['development_sentences']}s, "
                f"cal={summary['calibration_queries']}q/"
                f"{summary['calibration_sentences']}s, "
                f"test={summary['outer_test_queries']}q/"
                f"{summary['outer_test_sentences']}s"
            )

        manifest = manifest_payload(
            canonical_hash,
            assignments_hash,
            combined,
            outer_summaries,
        )

        write_outputs(
            combined,
            manifest,
        )

        print("[3/3] Output written and internally audited...")
        print(
            f"      PASS — {len(combined)} development/calibration rows"
        )
        print()
        print(f"Parquet : {COMBINED_OUTPUT_PATH}")
        print(f"Manifest: {MANIFEST_PATH}")
        print(
            f"SHA-256 : {manifest['derived_artifact_sha256']}"
        )
        print("=" * 78)
        return 0

    except Exception as exc:
        print()
        print("=" * 78)
        print("FAJC-RAG PREPARATION FAILED")
        print("=" * 78)
        print(str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
