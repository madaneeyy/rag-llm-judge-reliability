"""
Experiment 0.4 — Deterministic query/source-proxy nested 5-fold splits.

Important methodological constraint:
    MEMERAG-EXT exposes context entries only as {"text": ...}; it does not
    provide a document/source identifier. Therefore this script does NOT claim
    true source-level grouping.

    Instead, it uses:
      1. query-level grouping as the primary experimental unit; AND
      2. exact context-text overlap grouping as a conservative source proxy.

    Any two queries sharing an exactly identical context text are placed in the
    same connected grouping component, so an exact context passage cannot cross
    an outer or inner fold.

    The split assignment uses NO gold labels. Gold labels are only validated
    after the split is constructed.

The nested design is:
    Outer 5-fold:
        each query belongs to exactly one locked outer test fold.

    For each outer fold:
        only outer-train queries are partitioned into 5 inner folds.
        inner folds are used for development/calibration within that outer
        training set. The outer test fold never enters inner development.

Determinism:
    seed = 42
    assignment is deterministic from the frozen canonical dataset and seed.

Outputs:
    data\\processed\\memerag_ext_query_index.parquet
    splits\\memerag_ext_nested_assignments.parquet
    splits\\memerag_ext_nested_manifest.json
    reports\\dataset_audit\\memerag_ext_split_audit.md
    reports\\dataset_audit\\memerag_ext_split_audit.json

Ledger:
    EXP0_MEMERAG_0_4

Run from:
    <PROJECT_ROOT>

Command:
    python scripts\\06_build_memerag_nested_splits.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd


# ---------------------------------------------------------------------------
# Locked paths / constants
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CANONICAL_PATH = PROJECT_ROOT / "data" / "processed" / "memerag_ext_canonical.parquet"

QUERY_INDEX_PATH = PROJECT_ROOT / "data" / "processed" / "memerag_ext_query_index.parquet"
SPLIT_DIR = PROJECT_ROOT / "splits"
ASSIGNMENT_PATH = SPLIT_DIR / "memerag_ext_nested_assignments.parquet"
MANIFEST_PATH = SPLIT_DIR / "memerag_ext_nested_manifest.json"
AUDIT_DIR = PROJECT_ROOT / "reports" / "dataset_audit"
AUDIT_MD_PATH = AUDIT_DIR / "memerag_ext_split_audit.md"
AUDIT_JSON_PATH = AUDIT_DIR / "memerag_ext_split_audit.json"
LEDGER_PATH = PROJECT_ROOT / "experiments" / "ledger.csv"

SEED = 42
N_FOLDS = 5
EXPECTED_ROWS = 1352
EXPECTED_QUERIES = 750
LANGUAGES = ["EN", "DE", "ES", "FR", "HI"]

REQUIRED_CANONICAL_COLUMNS = {
    "dataset",
    "language",
    "query_id",
    "sentence_id",
    "query",
    "context_json",
    "sentence",
    "gold_factuality",
    "gold_relevance",
    "gold_fine_grained_factuality",
}

# Fields intentionally retained in the query index. These are all
# non-gold-derived structural fields used for grouping/leakage auditing.
QUERY_INDEX_COLUMNS = [
    "language",
    "query_id",
    "query_key",
    "n_sentence_rows",
    "n_context_entries",
    "context_hash_count",
    "context_hashes_json",
    "query_text_sha256",
    "context_group_id",
]


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def fail(message: str) -> "NoReturn":
    raise RuntimeError(message)


def ensure_project_root() -> None:
    if not PROJECT_ROOT.exists():
        fail(f"Project root does not exist: {PROJECT_ROOT}")

    if Path.cwd().resolve() != PROJECT_ROOT.resolve():
        fail(
            "Run this script from the project root:\n"
            f"  {PROJECT_ROOT}\n"
            f"Current directory: {Path.cwd().resolve()}"
        )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def stable_hash(text: str, seed: int) -> int:
    payload = f"{seed}\n{text}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def parse_context(context_json: Any, *, query_id: str) -> list[str]:
    if not isinstance(context_json, str):
        fail(
            f"context_json must be a string for query_id={query_id!r}; "
            f"observed {type(context_json).__name__}"
        )

    try:
        context = json.loads(context_json)
    except json.JSONDecodeError as exc:
        fail(f"Invalid context_json for query_id={query_id!r}: {exc}")

    if not isinstance(context, list):
        fail(
            f"MEMERAG context must be a list for query_id={query_id!r}; "
            f"observed {type(context).__name__}"
        )

    texts: list[str] = []
    for i, entry in enumerate(context):
        if not isinstance(entry, dict):
            fail(
                f"context_json query_id={query_id!r}: context[{i}] "
                f"must be an object, observed {type(entry).__name__}"
            )
        if set(entry.keys()) != {"text"}:
            fail(
                f"context_json query_id={query_id!r}: context[{i}] keys are "
                f"{sorted(entry.keys())!r}; expected exactly ['text']"
            )
        text = entry["text"]
        if not isinstance(text, str):
            fail(
                f"context_json query_id={query_id!r}: context[{i}].text "
                f"must be a string"
            )
        if not text:
            fail(
                f"context_json query_id={query_id!r}: context[{i}].text is empty"
            )
        texts.append(text)

    return texts


# ---------------------------------------------------------------------------
# Query aggregation and exact-context grouping
# ---------------------------------------------------------------------------

def build_query_index(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, set[str]]]:
    required = REQUIRED_CANONICAL_COLUMNS - set(df.columns)
    if required:
        fail(f"Canonical dataset missing required columns: {sorted(required)}")

    if len(df) != EXPECTED_ROWS:
        fail(f"Expected {EXPECTED_ROWS} sentence rows, observed {len(df)}")

    key_dupes = df.duplicated(
        subset=["language", "query_id", "sentence_id"],
        keep=False,
    )
    if key_dupes.any():
        fail("Duplicate (language, query_id, sentence_id) keys detected.")

    if df[["language", "query_id"]].isna().any().any():
        fail("Canonical dataset contains missing language/query_id.")

    query_rows: list[dict[str, Any]] = []
    context_to_queries: dict[str, set[str]] = defaultdict(set)

    for (language, query_id), group in df.groupby(
        ["language", "query_id"],
        sort=True,
        dropna=False,
    ):
        language = str(language).upper()
        query_id = str(query_id)

        queries = set(group["query"].astype(str).tolist())
        if len(queries) != 1:
            fail(f"Multiple query texts found for {language}/{query_id}")

        context_strings: set[str] = set()
        total_context_entries = None

        for value in group["context_json"].tolist():
            texts = parse_context(value, query_id=query_id)
            if total_context_entries is None:
                total_context_entries = len(texts)
            elif len(texts) != total_context_entries:
                fail(
                    f"Context entry count changes across sentences for "
                    f"{language}/{query_id}"
                )

            for text_value in texts:
                # Exact text hash is used as grouping key; actual text is not
                # written into split artifacts.
                text_hash = hashlib.sha256(
                    text_value.encode("utf-8")
                ).hexdigest()
                context_strings.add(text_hash)
                context_to_queries[text_hash].add(f"{language}::{query_id}")

        query_rows.append(
            {
                "language": language,
                "query_id": query_id,
                "n_sentence_rows": int(len(group)),
                "n_context_entries": int(total_context_entries or 0),
                "context_hash_count": len(context_strings),
                "context_hashes_json": json.dumps(
                    sorted(context_strings),
                    separators=(",", ":"),
                ),
 
                "query_text_sha256": hashlib.sha256(
                    next(iter(queries)).encode("utf-8")
                ).hexdigest(),
            }
        )

    query_df = pd.DataFrame(query_rows).sort_values(
        ["language", "query_id"],
        kind="mergesort",
    ).reset_index(drop=True)

    produced_query_columns = set(query_df.columns)
    missing_query_columns = [
        column for column in QUERY_INDEX_COLUMNS
        if column not in produced_query_columns
        and column != "query_key"
        and column != "context_group_id"
    ]
    if missing_query_columns:
        fail(
            "build_query_index() did not produce the required structural "
            f"fields: {missing_query_columns}"
        )

    if len(query_df) != EXPECTED_QUERIES:
        fail(
            f"Expected {EXPECTED_QUERIES} unique queries, observed {len(query_df)}"
        )

    observed_languages = sorted(query_df["language"].unique().tolist())
    if observed_languages != sorted(LANGUAGES):
        fail(
            f"Unexpected language set. Expected {sorted(LANGUAGES)}, "
            f"observed {observed_languages}"
        )

    language_counts = query_df.groupby("language").size().to_dict()
    for language in LANGUAGES:
        if int(language_counts.get(language, 0)) != 150:
            fail(
                f"Expected exactly 150 queries for {language}; "
                f"observed {language_counts.get(language, 0)}"
            )

    return query_df, context_to_queries


def connected_components(
    query_keys: list[str],
    context_to_queries: dict[str, set[str]],
) -> dict[str, int]:
    """Build components where queries share an exact context-text hash."""

    adjacency: dict[str, set[str]] = {q: set() for q in query_keys}

    for queries in context_to_queries.values():
        if len(queries) <= 1:
            continue

        ordered = sorted(queries)
        for i in range(len(ordered)):
            for j in range(i + 1, len(ordered)):
                a = ordered[i]
                b = ordered[j]
                adjacency[a].add(b)
                adjacency[b].add(a)

    component_id: dict[str, int] = {}
    next_id = 0

    for start in sorted(query_keys):
        if start in component_id:
            continue

        stack = [start]
        component_id[start] = next_id

        while stack:
            current = stack.pop()
            for neighbor in sorted(adjacency[current], reverse=True):
                if neighbor not in component_id:
                    component_id[neighbor] = next_id
                    stack.append(neighbor)

        next_id += 1

    return component_id


def build_groups(query_df: pd.DataFrame, component_ids: dict[str, int]) -> pd.DataFrame:
    work = query_df.copy()
    work["query_key"] = work["language"] + "::" + work["query_id"]
    work["context_group_id"] = work["query_key"].map(component_ids)

    if work["context_group_id"].isna().any():
        fail("Every query must belong to a context grouping component.")

    groups = (
        work.groupby("context_group_id", sort=True)
        .agg(
            n_queries=("query_key", "count"),
            n_sentences=("n_sentence_rows", "sum"),
            EN=("language", lambda x: int((x == "EN").sum())),
            DE=("language", lambda x: int((x == "DE").sum())),
            ES=("language", lambda x: int((x == "ES").sum())),
            FR=("language", lambda x: int((x == "FR").sum())),
            HI=("language", lambda x: int((x == "HI").sum())),
        )
        .reset_index()
    )

    groups["group_sort_hash"] = groups["context_group_id"].map(
        lambda x: stable_hash(str(x), SEED)
    )

    return groups


# ---------------------------------------------------------------------------
# Deterministic fold assignment
# ---------------------------------------------------------------------------

def assignment_cost(
    fold_counts: list[dict[str, int]],
    candidate_fold: int,
    group: pd.Series,
    targets: dict[str, float],
) -> float:
    """
    Cost function uses only structural/query-size features, never gold labels.

    Strongly prioritizes language query-count balance, then total sentence-row
    balance. A tiny deterministic fold tie-breaker is added at the end.
    """
    simulated = [dict(x) for x in fold_counts]
    target = simulated[candidate_fold]

    target["n_queries"] += int(group["n_queries"])
    target["n_sentences"] += int(group["n_sentences"])

    for language in LANGUAGES:
        target[language] += int(group[language])

    cost = 0.0

    for language in LANGUAGES:
        scale = max(targets[f"{language}_queries"], 1.0)
        for fold_info in simulated:
            deviation = fold_info[language] - targets[f"{language}_queries"]
            cost += 100.0 * (deviation / scale) ** 2

    sentence_scale = max(targets["sentences"], 1.0)
    for fold_info in simulated:
        deviation = fold_info["n_sentences"] - targets["sentences"]
        cost += 10.0 * (deviation / sentence_scale) ** 2

    query_scale = max(targets["queries"], 1.0)
    for fold_info in simulated:
        deviation = fold_info["n_queries"] - targets["queries"]
        cost += 2.0 * (deviation / query_scale) ** 2

    # Deterministic tie-break.
    cost += candidate_fold * 1e-9
    return cost


def assign_groups_to_folds(groups: pd.DataFrame, seed: int) -> dict[int, int]:
    if groups.empty:
        fail("No grouping components found.")

    total_queries = int(groups["n_queries"].sum())
    total_sentences = int(groups["n_sentences"].sum())

    targets = {
        "queries": total_queries / N_FOLDS,
        "sentences": total_sentences / N_FOLDS,
    }
    for language in LANGUAGES:
        targets[f"{language}_queries"] = (
            int((groups[language]).sum()) / N_FOLDS
        )

    ordered = groups.copy()
    ordered["priority_hash"] = ordered.apply(
        lambda row: stable_hash(
            f"{seed}|{int(row['context_group_id'])}",
            seed,
        ),
        axis=1,
    )

    ordered = ordered.sort_values(
        ["n_queries", "n_sentences", "priority_hash"],
        ascending=[False, False, True],
        kind="mergesort",
    )

    fold_counts = [
        {
            "n_queries": 0,
            "n_sentences": 0,
            **{language: 0 for language in LANGUAGES},
        }
        for _ in range(N_FOLDS)
    ]

    group_to_fold: dict[int, int] = {}

    for _, group in ordered.iterrows():
        costs = [
            assignment_cost(fold_counts, fold, group, targets)
            for fold in range(N_FOLDS)
        ]
        best_fold = min(range(N_FOLDS), key=lambda x: (costs[x], x))
        group_id = int(group["context_group_id"])

        group_to_fold[group_id] = best_fold
        fold_counts[best_fold]["n_queries"] += int(group["n_queries"])
        fold_counts[best_fold]["n_sentences"] += int(group["n_sentences"])
        for language in LANGUAGES:
            fold_counts[best_fold][language] += int(group[language])

    return group_to_fold


def assign_outer_and_inner_folds(
    query_df: pd.DataFrame,
) -> pd.DataFrame:
    work = query_df.copy()
    work["query_key"] = work["language"] + "::" + work["query_id"]

    query_keys = work["query_key"].tolist()
    context_to_queries: dict[str, set[str]] = defaultdict(set)

    for _, row in work.iterrows():
        hashes = json.loads(row["context_hashes_json"])
        for h in hashes:
            context_to_queries[h].add(row["query_key"])

    components = connected_components(query_keys, context_to_queries)

    # build_groups() returns the aggregated component table, not the query
    # table itself. Explicitly attach the component ID to every query before
    # looking up its outer-fold assignment.
    work["context_group_id"] = work["query_key"].map(components)
    if work["context_group_id"].isna().any():
        missing_keys = work.loc[
            work["context_group_id"].isna(), "query_key"
        ].tolist()
        fail(
            "Missing context-group assignment for query keys: "
            f"{missing_keys[:20]}"
        )
    work["context_group_id"] = work["context_group_id"].astype(int)

    groups = build_groups(work, components)

    outer_group_folds = assign_groups_to_folds(groups, SEED)
    work["outer_fold"] = work["context_group_id"].map(outer_group_folds).astype(int)

    if set(work["outer_fold"].unique()) != set(range(N_FOLDS)):
        fail("Outer assignment did not produce all five folds.")

    work["inner_fold"] = -1

    # For each outer fold, partition only its training queries.
    for outer_fold in range(N_FOLDS):
        train_mask = work["outer_fold"] != outer_fold
        train = work.loc[train_mask].copy()

        if train.empty:
            fail(f"Outer fold {outer_fold} has no training queries.")

        train_query_keys = train["query_key"].tolist()

        inner_context_to_queries: dict[str, set[str]] = defaultdict(set)
        for _, row in train.iterrows():
            for h in json.loads(row["context_hashes_json"]):
                inner_context_to_queries[h].add(row["query_key"])

        inner_components = connected_components(
            train_query_keys,
            inner_context_to_queries,
        )

        train_for_groups = train.copy()
        train_groups = build_groups(train_for_groups, inner_components)
        inner_group_folds = assign_groups_to_folds(
            train_groups,
            seed=SEED + 1000 * (outer_fold + 1),
        )

        inner_component_column = train_for_groups["query_key"].map(
            inner_components
        )
        if inner_component_column.isna().any():
            missing_keys = train_for_groups.loc[
                inner_component_column.isna(), "query_key"
            ].tolist()
            fail(
                f"Outer fold {outer_fold}: missing inner context-group assignment "
                f"for query keys: {missing_keys[:20]}"
            )

        inner_assignments = inner_component_column.map(inner_group_folds)

        if inner_assignments.isna().any():
            fail(f"Missing inner assignment for outer fold {outer_fold}")

        work.loc[train_mask, "inner_fold"] = inner_assignments.astype(int).to_numpy()

    return work


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_splits(assignments: pd.DataFrame) -> dict[str, Any]:
    errors: list[str] = []

    if len(assignments) != EXPECTED_QUERIES:
        errors.append(
            f"Expected {EXPECTED_QUERIES} query assignments; observed {len(assignments)}"
        )

    expected_keys = set(
        assignments["language"].astype(str)
        + "::"
        + assignments["query_id"].astype(str)
    )
    if len(expected_keys) != EXPECTED_QUERIES:
        errors.append("Duplicate query assignments detected.")

    outer_values = sorted(assignments["outer_fold"].unique().tolist())
    if outer_values != list(range(N_FOLDS)):
        errors.append(f"Outer folds are {outer_values}; expected 0..4.")

    outer_summary: list[dict[str, Any]] = []

    for outer_fold in range(N_FOLDS):
        test = assignments[assignments["outer_fold"] == outer_fold]
        train = assignments[assignments["outer_fold"] != outer_fold]

        test_keys = set(test["query_key"])
        train_keys = set(train["query_key"])

        if test_keys & train_keys:
            errors.append(f"Outer query leakage in fold {outer_fold}.")

        if len(test) == 0 or len(train) == 0:
            errors.append(f"Outer fold {outer_fold} has empty train/test.")

        # Exact context grouping cannot cross outer folds.
        grouped = assignments.groupby("context_group_id")["outer_fold"].nunique()
        if (grouped > 1).any():
            bad = grouped[grouped > 1].to_dict()
            errors.append(
                f"Exact-context grouping crosses outer folds: {bad}"
            )

        inner_values = sorted(
            int(x)
            for x in train["inner_fold"].unique().tolist()
        )
        if inner_values != list(range(N_FOLDS)):
            errors.append(
                f"Outer fold {outer_fold}: inner folds are {inner_values}; expected 0..4."
            )

        all_inner_test_sets: list[set[str]] = []

        for inner_fold in range(N_FOLDS):
            inner_dev = train[train["inner_fold"] == inner_fold]
            inner_train = train[train["inner_fold"] != inner_fold]

            dev_keys = set(inner_dev["query_key"])
            inner_train_keys = set(inner_train["query_key"])

            if dev_keys & inner_train_keys:
                errors.append(
                    f"Inner query leakage in outer={outer_fold}, inner={inner_fold}."
                )

            if test_keys & dev_keys:
                errors.append(
                    f"Outer-test query entered inner-dev: outer={outer_fold}, inner={inner_fold}."
                )

            if test_keys & inner_train_keys:
                errors.append(
                    f"Outer-test query entered inner-train: outer={outer_fold}, inner={inner_fold}."
                )

            all_inner_test_sets.append(dev_keys)

        union_inner = set().union(*all_inner_test_sets)
        if union_inner != train_keys:
            errors.append(
                f"Inner folds do not partition outer-train queries for outer={outer_fold}."
            )

        if len(union_inner) != sum(len(x) for x in all_inner_test_sets):
            errors.append(
                f"A query appears in multiple inner-dev folds for outer={outer_fold}."
            )

        inner_grouped = train.groupby("context_group_id")["inner_fold"].nunique()
        if (inner_grouped > 1).any():
            bad = inner_grouped[inner_grouped > 1].to_dict()
            errors.append(
                f"Exact-context grouping crosses inner folds for outer={outer_fold}: {bad}"
            )

        outer_summary.append(
            {
                "outer_fold": outer_fold,
                "test_queries": int(len(test)),
                "train_queries": int(len(train)),
                "test_sentences": int(test["n_sentence_rows"].sum()),
                "train_sentences": int(train["n_sentence_rows"].sum()),
                "train_by_language": {
                    lang: int((train["language"] == lang).sum())
                    for lang in LANGUAGES
                },
                "test_by_language": {
                    lang: int((test["language"] == lang).sum())
                    for lang in LANGUAGES
                },
                "inner": {
                    str(inner_fold): {
                        "dev_queries": int(
                            (train["inner_fold"] == inner_fold).sum()
                        ),
                        "dev_sentences": int(
                            train.loc[
                                train["inner_fold"] == inner_fold,
                                "n_sentence_rows",
                            ].sum()
                        ),
                    }
                    for inner_fold in range(N_FOLDS)
                },
            }
        )

    if errors:
        fail(
            "Split validation failed:\n- "
            + "\n- ".join(errors)
        )

    # Count exact duplicated-context query connections for transparency.
    context_hash_query_counts: dict[str, int] = defaultdict(int)
    for _, row in assignments.iterrows():
        for h in json.loads(row["context_hashes_json"]):
            context_hash_query_counts[h] += 1

    shared_context_hashes = {
        h: count
        for h, count in context_hash_query_counts.items()
        if count > 1
    }

    return {
        "errors": [],
        "outer_summary": outer_summary,
        "shared_exact_context_hash_count": len(shared_context_hashes),
        "max_queries_per_exact_context_hash": (
            max(shared_context_hashes.values())
            if shared_context_hashes
            else 1
        ),
        "n_context_groups": int(assignments["context_group_id"].nunique()),
        "max_queries_per_context_group": int(
            assignments.groupby("context_group_id").size().max()
        ),
    }


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------

def write_query_index(query_df: pd.DataFrame) -> str:
    QUERY_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)

    output = QUERY_INDEX_PATH.with_suffix(".tmp.parquet")
    query_df.to_parquet(output, index=False, engine="pyarrow")
    digest = sha256_file(output)

    if QUERY_INDEX_PATH.exists():
        existing_hash = sha256_file(QUERY_INDEX_PATH)
        if existing_hash != digest:
            output.unlink()
            fail(
                f"Existing query index differs from deterministic rebuild:\n"
                f"Existing: {existing_hash}\nNew: {digest}"
            )
        output.unlink()
        return existing_hash

    os.replace(output, QUERY_INDEX_PATH)
    return digest


def write_assignments(assignments: pd.DataFrame) -> str:
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)

    columns = [
        "language",
        "query_id",
        "query_key",
        "n_sentence_rows",
        "n_context_entries",
        "context_group_id",
        "outer_fold",
        "inner_fold",
    ]

    output_df = assignments[columns].sort_values(
        ["outer_fold", "inner_fold", "language", "query_id"],
        kind="mergesort",
    ).reset_index(drop=True)

    temp = ASSIGNMENT_PATH.with_suffix(".tmp.parquet")
    output_df.to_parquet(temp, index=False, engine="pyarrow")
    digest = sha256_file(temp)

    if ASSIGNMENT_PATH.exists():
        existing_hash = sha256_file(ASSIGNMENT_PATH)
        if existing_hash != digest:
            temp.unlink()
            fail(
                f"Existing split assignment differs from deterministic rebuild:\n"
                f"Existing: {existing_hash}\nNew: {digest}"
            )
        temp.unlink()
        return existing_hash

    os.replace(temp, ASSIGNMENT_PATH)
    return digest


def make_manifest(
    query_index_hash: str,
    assignment_hash: str,
    assignments: pd.DataFrame,
    validation: dict[str, Any],
) -> dict[str, Any]:
    # Nested split manifests are deterministic and should not contain wall
    # clock timestamps that change on rerun.
    manifest = {
        "experiment_id": "EXP0_MEMERAG_0_4",
        "status": "PASS",
        "dataset": "MEMERAG-EXT",
        "seed": SEED,
        "n_folds": N_FOLDS,
        "design": {
            "outer": "5-fold",
            "inner": "5-fold within each outer-training partition",
            "primary_group": "language + query_id",
            "source_proxy": (
                "exact context-text overlap connected components; true source "
                "IDs are unavailable in the canonical MEMERAG-EXT schema"
            ),
            "uses_gold_labels_for_assignment": False,
            "split_artifacts_contain_gold_aggregates": False,
        },
        "expected_queries": EXPECTED_QUERIES,
        "expected_sentence_rows": EXPECTED_ROWS,
        "query_index": {
            "path": str(QUERY_INDEX_PATH),
            "sha256": query_index_hash,
        },
        "assignments": {
            "path": str(ASSIGNMENT_PATH),
            "sha256": assignment_hash,
        },
        "validation": validation,
        "important_non_claim": (
            "Because MEMERAG-EXT provides context text but no source/document "
            "identifier, these splits guarantee query-level isolation and "
            "exact-context-text isolation. They do not prove source-document "
            "isolation for passages that share a latent source without identical text."
        ),
    }

    return manifest


def write_manifest(manifest: dict[str, Any]) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(
        manifest,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    )

    if MANIFEST_PATH.exists():
        existing = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        if existing != manifest:
            fail(
                f"Existing nested split manifest differs from deterministic rebuild: "
                f"{MANIFEST_PATH}"
            )
        return

    MANIFEST_PATH.write_text(serialized + "\n", encoding="utf-8")


def write_audit_report(
    manifest: dict[str, Any],
    assignments: pd.DataFrame,
) -> None:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    v = manifest["validation"]

    lines = [
        "# MEMERAG-EXT Nested Split Audit",
        "",
        f"- Experiment ID: `{manifest['experiment_id']}`",
        f"- Status: **{manifest['status']}**",
        f"- Seed: **{manifest['seed']}**",
        f"- Outer folds: **{manifest['n_folds']}**",
        f"- Inner folds per outer fold: **{manifest['n_folds']}**",
        "",
        "## Leakage policy",
        "",
        "- All sentence rows belonging to the same `language + query_id` stay together.",
        "- Exact identical context text is treated as a conservative source proxy.",
        "- Exact-context connected components cannot cross outer or inner folds.",
        "- Gold labels are not used to construct fold assignments.",
        "",
        "**Limitation:** MEMERAG-EXT exposes no source/document identifier, so true",
        "source-level independence cannot be proven from this schema alone.",
        "",
        "## Dataset",
        "",
        f"- Sentence rows: **{manifest['expected_sentence_rows']}**",
        f"- Queries: **{manifest['expected_queries']}**",
        f"- Context grouping components: **{v['n_context_groups']}**",
        f"- Max queries in one context group: **{v['max_queries_per_context_group']}**",
        f"- Exact context hashes shared across queries: **{v['shared_exact_context_hash_count']}**",
        f"- Maximum queries sharing an exact context hash: **{v['max_queries_per_exact_context_hash']}**",
        "",
        "## Outer folds",
        "",
    ]

    for summary in v["outer_summary"]:
        lines.extend(
            [
                f"### Outer fold {summary['outer_fold']}",
                "",
                f"- Train queries: **{summary['train_queries']}**",
                f"- Test queries: **{summary['test_queries']}**",
                f"- Train sentences: **{summary['train_sentences']}**",
                f"- Test sentences: **{summary['test_sentences']}**",
                f"- Train by language: `{summary['train_by_language']}`",
                f"- Test by language: `{summary['test_by_language']}`",
                "",
                "| Inner fold | Development queries | Development sentences |",
                "|---:|---:|---:|",
            ]
        )

        for inner_fold in range(N_FOLDS):
            item = summary["inner"][str(inner_fold)]
            lines.append(
                f"| {inner_fold} | {item['dev_queries']} | {item['dev_sentences']} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Frozen artifacts",
            "",
            f"- Query index: `{QUERY_INDEX_PATH}`",
            f"- Query index SHA-256: `{manifest['query_index']['sha256']}`",
            f"- Nested assignments: `{ASSIGNMENT_PATH}`",
            f"- Nested assignments SHA-256: `{manifest['assignments']['sha256']}`",
            f"- Manifest: `{MANIFEST_PATH}`",
            "",
            "## Validation",
            "",
            "All query partition, nested partition, and exact-context leakage checks passed.",
            "",
        ]
    )

    AUDIT_MD_PATH.write_text("\n".join(lines), encoding="utf-8")

    AUDIT_JSON_PATH.write_text(
        json.dumps(
            {
                "experiment_id": manifest["experiment_id"],
                "validation": v,
                "query_index_sha256": manifest["query_index"]["sha256"],
                "assignment_sha256": manifest["assignments"]["sha256"],
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Ledger
# ---------------------------------------------------------------------------

def detect_ledger_columns(fieldnames: list[str]) -> dict[str, str]:
    aliases = {
        "experiment_id": {"experiment_id", "experiment", "id", "exp_id"},
        "status": {"status", "state"},
        "date": {"date", "timestamp", "datetime", "created_at"},
        "description": {"description", "summary", "notes", "detail"},
        "result": {"result", "outcome", "finding"},
        "artifact": {"artifact", "artifacts", "output", "outputs", "path"},
    }

    normalized = {f.strip().lower(): f for f in fieldnames}
    mapping: dict[str, str] = {}
    missing: list[str] = []

    for semantic, candidates in aliases.items():
        matches = [normalized[c] for c in candidates if c in normalized]
        if not matches:
            missing.append(semantic)
        else:
            mapping[semantic] = matches[0]

    if missing:
        fail(
            f"Ledger schema missing required fields {missing}; "
            f"existing columns={fieldnames}"
        )

    return mapping


def update_ledger(manifest: dict[str, Any]) -> None:
    if not LEDGER_PATH.exists():
        fail(f"Missing project ledger: {LEDGER_PATH}")

    if LEDGER_PATH.stat().st_size == 0:
        fail(
            "Project ledger is unexpectedly empty after Experiment 0.2 freeze."
        )

    with LEDGER_PATH.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            fail(f"Ledger has no header: {LEDGER_PATH}")
        fieldnames = reader.fieldnames
        mapping = detect_ledger_columns(fieldnames)
        rows = list(reader)

    experiment_id = manifest["experiment_id"]
    entry = {
        "experiment_id": experiment_id,
        "status": manifest["status"],
        "date": "Experiment-0-freeze-derived",
        "description": (
            "Deterministic query-grouped nested 5-fold cross-fitting splits "
            "with exact-context-overlap source proxy."
        ),
        "result": (
            "PASS: 750 queries assigned to 5 outer folds; each outer training "
            "partition has 5 inner folds; query and exact-context leakage checks passed."
        ),
        "artifact": (
            f"{ASSIGNMENT_PATH}; {MANIFEST_PATH}; "
            f"{AUDIT_MD_PATH}; {QUERY_INDEX_PATH}"
        ),
    }

    existing = [
        row for row in rows
        if row.get(mapping["experiment_id"], "").strip() == experiment_id
    ]

    if existing:
        if len(existing) > 1:
            fail(f"Multiple ledger rows found for {experiment_id!r}")

        for semantic, column in mapping.items():
            if existing[0].get(column, "") != entry[semantic]:
                fail(
                    f"Ledger row {experiment_id!r} conflicts in {column!r}.\n"
                    f"Expected: {entry[semantic]}\n"
                    f"Observed: {existing[0].get(column, '')}"
                )

        print(f"Ledger entry already exists and matches: {experiment_id}")
        return

    new_row = {column: "" for column in fieldnames}
    for semantic, column in mapping.items():
        new_row[column] = entry[semantic]

    with LEDGER_PATH.open("a", encoding="utf-8", newline="") as f:
        csv.DictWriter(f, fieldnames=fieldnames).writerow(new_row)

    print(f"Ledger entry frozen: {experiment_id}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    try:
        ensure_project_root()

        if not CANONICAL_PATH.exists():
            fail(f"Missing canonical dataset: {CANONICAL_PATH}")

        df = pd.read_parquet(CANONICAL_PATH, engine="pyarrow")

        print("=" * 70)
        print("MEMERAG-EXT NESTED 5-FOLD SPLIT CONSTRUCTION")
        print("=" * 70)
        print(f"Canonical dataset: {CANONICAL_PATH}")
        print(f"Rows: {len(df)}")

        query_df, _ = build_query_index(df)

        print(f"Unique queries: {len(query_df)}")
        print("Languages:", query_df["language"].value_counts().sort_index().to_dict())

        assignments = assign_outer_and_inner_folds(query_df)

        validation = validate_splits(assignments)

        # Only write after all validation has passed.
        missing_query_index_columns = [
            column for column in QUERY_INDEX_COLUMNS
            if column not in assignments.columns
        ]
        if missing_query_index_columns:
            fail(
                "Assignments are missing required query-index columns: "
                f"{missing_query_index_columns}"
            )

        query_index_hash = write_query_index(
            assignments[QUERY_INDEX_COLUMNS].sort_values(
                ["language", "query_id"],
                kind="mergesort",
            )
        )

        assignment_hash = write_assignments(assignments)

        manifest = make_manifest(
            query_index_hash,
            assignment_hash,
            assignments,
            validation,
        )

        write_manifest(manifest)
        write_audit_report(manifest, assignments)
        update_ledger(manifest)

        print()
        print("=" * 70)
        print("MEMERAG-EXT NESTED SPLIT CONSTRUCTION COMPLETE")
        print("=" * 70)
        print(f"Queries             : {EXPECTED_QUERIES}")
        print(f"Sentence rows       : {EXPECTED_ROWS}")
        print(f"Outer folds         : {N_FOLDS}")
        print(f"Inner folds/outer   : {N_FOLDS}")
        print(
            f"Context groups      : {validation['n_context_groups']}"
        )
        print(
            "Shared exact context: "
            f"{validation['shared_exact_context_hash_count']} hash(es)"
        )
        print(f"Query index         : {QUERY_INDEX_PATH}")
        print(f"Assignments         : {ASSIGNMENT_PATH}")
        print(f"Manifest            : {MANIFEST_PATH}")
        print(f"Audit report        : {AUDIT_MD_PATH}")
        print(f"Audit JSON          : {AUDIT_JSON_PATH}")
        print(f"Ledger              : {LEDGER_PATH}")
        print()
        print("Gold labels used for assignment: NO")
        print("Outer/inner query leakage check: PASS")
        print("Exact-context leakage check     : PASS")
        print("=" * 70)

        return 0

    except Exception as exc:
        print()
        print("=" * 70)
        print("MEMERAG-EXT NESTED SPLIT CONSTRUCTION FAILED")
        print("=" * 70)
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
