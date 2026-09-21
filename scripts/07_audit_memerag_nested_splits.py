r"""
Experiment 0.4b — Independent audit of the frozen MEMERAG-EXT nested folds.

This audit DOES NOT construct or modify folds.
It reads:
    splits\memerag_ext_nested_assignments.parquet
    splits\memerag_ext_nested_manifest.json
    data\processed\memerag_ext_query_index.parquet

It independently checks:
- 750 unique query assignments
- exactly 5 outer folds
- outer fold sizes and language balance
- each outer-training partition has exactly 5 inner folds
- inner-fold sizes and language balance
- no query appears in more than one fold
- context groups stay intact
- no outer-test query appears in any corresponding inner partition
- no gold-label columns are present in the split artifact
- deterministic assignment hash matches the manifest
- context-group concentration / largest groups

It writes an audit only; it never modifies the split artifacts.

Run:
    python scripts\07_audit_memerag_nested_splits.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(r"D:\rag-llm-judge-reliability")
ASSIGNMENT_PATH = PROJECT_ROOT / "splits" / "memerag_ext_nested_assignments.parquet"
MANIFEST_PATH = PROJECT_ROOT / "splits" / "memerag_ext_nested_manifest.json"
QUERY_INDEX_PATH = PROJECT_ROOT / "data" / "processed" / "memerag_ext_query_index.parquet"

AUDIT_DIR = PROJECT_ROOT / "reports" / "dataset_audit"
AUDIT_MD_PATH = AUDIT_DIR / "memerag_ext_nested_split_independent_audit.md"
AUDIT_JSON_PATH = AUDIT_DIR / "memerag_ext_nested_split_independent_audit.json"

EXPECTED_QUERIES = 750
EXPECTED_OUTER_FOLDS = 5
EXPECTED_INNER_FOLDS = 5
LANGUAGES = ["DE", "EN", "ES", "FR", "HI"]

REQUIRED_ASSIGNMENT_COLUMNS = {
    "language",
    "query_id",
    "query_key",
    "n_sentence_rows",
    "n_context_entries",
    "context_group_id",
    "outer_fold",
    "inner_fold",
}

FORBIDDEN_GOLD_TOKENS = {
    "gold_factuality",
    "gold_relevance",
    "gold_fine_grained_factuality",
    "raw_factuality_json",
    "raw_relevance_json",
    "raw_fine_grained_factuality_json",
}


def fail(message: str) -> "NoReturn":
    raise RuntimeError(message)


def ensure_project_root() -> None:
    if Path.cwd().resolve() != PROJECT_ROOT.resolve():
        fail(
            "Run from the project root:\n"
            f"Expected: {PROJECT_ROOT}\n"
            f"Observed: {Path.cwd().resolve()}"
        )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_manifest() -> dict[str, Any]:
    if not MANIFEST_PATH.exists():
        fail(f"Missing manifest: {MANIFEST_PATH}")
    try:
        obj = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        fail(f"Invalid JSON manifest: {exc}")
    if not isinstance(obj, dict):
        fail("Manifest root must be an object.")
    return obj


def validate_assignment_schema(df: pd.DataFrame) -> None:
    missing = sorted(REQUIRED_ASSIGNMENT_COLUMNS - set(df.columns))
    if missing:
        fail(f"Assignment file missing columns: {missing}")

    present_forbidden = sorted(
        FORBIDDEN_GOLD_TOKENS.intersection(set(df.columns))
    )
    if present_forbidden:
        fail(
            "Gold-derived columns are present in the split artifact: "
            f"{present_forbidden}"
        )


def audit() -> dict[str, Any]:
    for path in (ASSIGNMENT_PATH, MANIFEST_PATH, QUERY_INDEX_PATH):
        if not path.exists():
            fail(f"Missing required artifact: {path}")

    assignments = pd.read_parquet(ASSIGNMENT_PATH, engine="pyarrow")
    query_index = pd.read_parquet(QUERY_INDEX_PATH, engine="pyarrow")
    manifest = load_manifest()

    validate_assignment_schema(assignments)

    if len(assignments) != EXPECTED_QUERIES:
        fail(
            f"Expected {EXPECTED_QUERIES} assignment rows; "
            f"observed {len(assignments)}"
        )

    if len(query_index) != EXPECTED_QUERIES:
        fail(
            f"Expected {EXPECTED_QUERIES} query-index rows; "
            f"observed {len(query_index)}"
        )

    assignments = assignments.copy()
    assignments["query_key"] = (
        assignments["language"].astype(str).str.upper()
        + "::"
        + assignments["query_id"].astype(str)
    )

    query_index = query_index.copy()
    query_index["query_key"] = (
        query_index["language"].astype(str).str.upper()
        + "::"
        + query_index["query_id"].astype(str)
    )

    if assignments["query_key"].nunique() != EXPECTED_QUERIES:
        fail("Duplicate query assignments detected.")

    if set(assignments["query_key"]) != set(query_index["query_key"]):
        fail("Assignment query set differs from canonical query index.")

    if not assignments["outer_fold"].isin(range(EXPECTED_OUTER_FOLDS)).all():
        fail("Invalid outer fold value detected.")

    if not assignments["inner_fold"].isin(range(EXPECTED_INNER_FOLDS)).all():
        fail("Invalid inner fold value detected.")

    outer_group_crossings = (
        assignments.groupby("context_group_id")["outer_fold"].nunique()
    )
    if (outer_group_crossings > 1).any():
        fail(
            "A context group crosses outer folds: "
            + str(outer_group_crossings[outer_group_crossings > 1].to_dict())
        )

    # Query-index context group IDs must agree exactly.
    merged = assignments[
        ["query_key", "context_group_id"]
    ].merge(
        query_index[["query_key", "context_group_id"]],
        on="query_key",
        suffixes=("_assignment", "_index"),
        how="outer",
        indicator=True,
    )

    if not (merged["_merge"] == "both").all():
        fail("Assignment/query-index query sets do not match.")

    group_mismatch = merged[
        merged["context_group_id_assignment"]
        != merged["context_group_id_index"]
    ]
    if not group_mismatch.empty:
        fail("Assignment and query-index context-group IDs disagree.")

    outer_summary: list[dict[str, Any]] = []
    inner_summary: dict[str, Any] = {}

    for outer_fold in range(EXPECTED_OUTER_FOLDS):
        test = assignments[assignments["outer_fold"] == outer_fold]
        train = assignments[assignments["outer_fold"] != outer_fold]

        test_keys = set(test["query_key"])
        train_keys = set(train["query_key"])

        if test_keys & train_keys:
            fail(f"Outer leakage in outer fold {outer_fold}.")

        if len(test) == 0 or len(train) == 0:
            fail(f"Empty outer train/test in fold {outer_fold}.")

        inner_items: dict[str, Any] = {}
        inner_dev_sets: list[set[str]] = []

        for inner_fold in range(EXPECTED_INNER_FOLDS):
            dev = train[train["inner_fold"] == inner_fold]
            inner_train = train[train["inner_fold"] != inner_fold]

            dev_keys = set(dev["query_key"])
            inner_train_keys = set(inner_train["query_key"])
            inner_dev_sets.append(dev_keys)

            if dev_keys & inner_train_keys:
                fail(
                    f"Inner leakage: outer={outer_fold}, inner={inner_fold}"
                )

            if test_keys & dev_keys:
                fail(
                    f"Outer-test query in inner-dev: "
                    f"outer={outer_fold}, inner={inner_fold}"
                )

            if test_keys & inner_train_keys:
                fail(
                    f"Outer-test query in inner-train: "
                    f"outer={outer_fold}, inner={inner_fold}"
                )

            inner_group_crossings = (
                train.groupby("context_group_id")["inner_fold"].nunique()
            )
            if (inner_group_crossings > 1).any():
                fail(
                    f"Context group crosses inner folds for outer={outer_fold}: "
                    f"{inner_group_crossings[inner_group_crossings > 1].to_dict()}"
                )

            inner_items[str(inner_fold)] = {
                "dev_queries": int(len(dev)),
                "dev_sentences": int(dev["n_sentence_rows"].sum()),
                "dev_by_language": {
                    lang: int((dev["language"] == lang).sum())
                    for lang in sorted(dev["language"].unique())
                },
            }

        union_inner = set().union(*inner_dev_sets)
        if union_inner != train_keys:
            fail(
                f"Inner folds do not partition outer-train queries "
                f"for outer={outer_fold}."
            )

        if len(union_inner) != sum(len(s) for s in inner_dev_sets):
            fail(
                f"Query appears in multiple inner-dev folds "
                f"for outer={outer_fold}."
            )

        outer_summary.append(
            {
                "outer_fold": outer_fold,
                "train_queries": int(len(train)),
                "test_queries": int(len(test)),
                "train_sentences": int(train["n_sentence_rows"].sum()),
                "test_sentences": int(test["n_sentence_rows"].sum()),
                "train_by_language": {
                    lang: int((train["language"] == lang).sum())
                    for lang in LANGUAGES
                },
                "test_by_language": {
                    lang: int((test["language"] == lang).sum())
                    for lang in LANGUAGES
                },
            }
        )
        inner_summary[str(outer_fold)] = inner_items

    # Group-size distribution.
    group_sizes = assignments.groupby("context_group_id").size()
    group_size_counts = {
        str(int(size)): int(count)
        for size, count in sorted(group_sizes.value_counts().items())
    }

    largest_groups = []
    for group_id, size in (
        group_sizes.sort_values(ascending=False).head(20).items()
    ):
        rows = assignments[assignments["context_group_id"] == group_id]
        largest_groups.append(
            {
                "context_group_id": int(group_id),
                "queries": int(size),
                "languages": sorted(rows["language"].unique().tolist()),
                "query_keys": sorted(rows["query_key"].tolist()),
                "outer_fold": int(rows["outer_fold"].iloc[0]),
            }
        )

    assignment_hash = sha256_file(ASSIGNMENT_PATH)
    query_index_hash = sha256_file(QUERY_INDEX_PATH)

    manifest_assignment_hash = (
        manifest.get("assignments", {}).get("sha256")
    )
    manifest_query_hash = (
        manifest.get("query_index", {}).get("sha256")
    )

    if manifest_assignment_hash != assignment_hash:
        fail(
            "Assignment SHA-256 does not match manifest.\n"
            f"Manifest: {manifest_assignment_hash}\n"
            f"Observed: {assignment_hash}"
        )

    if manifest_query_hash != query_index_hash:
        fail(
            "Query-index SHA-256 does not match manifest.\n"
            f"Manifest: {manifest_query_hash}\n"
            f"Observed: {query_index_hash}"
        )

    return {
        "status": "PASS",
        "experiment_id": "EXP0_MEMERAG_0_4B",
        "assignment_sha256": assignment_hash,
        "query_index_sha256": query_index_hash,
        "n_queries": int(len(assignments)),
        "n_context_groups": int(assignments["context_group_id"].nunique()),
        "context_group_size_distribution": group_size_counts,
        "largest_context_groups": largest_groups,
        "outer_folds": outer_summary,
        "inner_folds": inner_summary,
        "forbidden_gold_columns_present": [],
        "notes": [
            "This is an independent audit; no fold assignments were changed.",
            "True document/source isolation remains unprovable because MEMERAG-EXT lacks source IDs.",
        ],
    }


def write_outputs(result: dict[str, Any]) -> None:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    AUDIT_JSON_PATH.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# MEMERAG-EXT Independent Nested-Split Audit",
        "",
        f"- Status: **{result['status']}**",
        f"- Experiment ID: `{result['experiment_id']}`",
        f"- Queries: **{result['n_queries']}**",
        f"- Context groups: **{result['n_context_groups']}**",
        f"- Assignment SHA-256: `{result['assignment_sha256']}`",
        f"- Query-index SHA-256: `{result['query_index_sha256']}`",
        "",
        "## Gold leakage check",
        "",
        "- Gold-derived columns present in assignments: **None**",
        "",
        "## Context-group size distribution",
        "",
        "| Group size (queries) | Number of groups |",
        "|---:|---:|",
    ]

    for size, count in result["context_group_size_distribution"].items():
        lines.append(f"| {size} | {count} |")

    lines.extend(["", "## Outer folds", ""])

    for item in result["outer_folds"]:
        lines.extend(
            [
                f"### Outer fold {item['outer_fold']}",
                "",
                f"- Train queries: **{item['train_queries']}**",
                f"- Test queries: **{item['test_queries']}**",
                f"- Train sentences: **{item['train_sentences']}**",
                f"- Test sentences: **{item['test_sentences']}**",
                f"- Train by language: `{item['train_by_language']}`",
                f"- Test by language: `{item['test_by_language']}`",
                "",
            ]
        )

    lines.extend(
        [
            "## Largest context groups",
            "",
            "| Group | Queries | Languages | Outer fold |",
            "|---:|---:|---|---:|",
        ]
    )

    for group in result["largest_context_groups"]:
        lines.append(
            f"| {group['context_group_id']} | "
            f"{group['queries']} | "
            f"{', '.join(group['languages'])} | "
            f"{group['outer_fold']} |"
        )

    lines.extend(
        [
            "",
            "## Methodological limitation",
            "",
            "MEMERAG-EXT provides context text but no source/document identifier. "
            "Therefore the audit proves query-level and exact-context-text isolation, "
            "not latent source-document isolation.",
            "",
        ]
    )

    AUDIT_MD_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    try:
        ensure_project_root()
        result = audit()
        write_outputs(result)

        print("=" * 70)
        print("MEMERAG-EXT INDEPENDENT NESTED-SPLIT AUDIT COMPLETE")
        print("=" * 70)
        print(f"Queries              : {result['n_queries']}")
        print(f"Context groups       : {result['n_context_groups']}")
        print(
            "Assignment SHA-256  : "
            f"{result['assignment_sha256']}"
        )
        print(
            "Query index SHA-256 : "
            f"{result['query_index_sha256']}"
        )
        print()
        for item in result["outer_folds"]:
            print(
                f"Outer {item['outer_fold']}: "
                f"train={item['train_queries']} queries / "
                f"test={item['test_queries']} queries / "
                f"train_sentences={item['train_sentences']} / "
                f"test_sentences={item['test_sentences']}"
            )
        print()
        print("Gold-derived columns in assignments: NONE")
        print("Independent leakage checks: PASS")
        print(f"Markdown: {AUDIT_MD_PATH}")
        print(f"JSON    : {AUDIT_JSON_PATH}")
        print("=" * 70)
        return 0

    except Exception as exc:
        print()
        print("=" * 70)
        print("MEMERAG-EXT INDEPENDENT NESTED-SPLIT AUDIT FAILED")
        print("=" * 70)
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
