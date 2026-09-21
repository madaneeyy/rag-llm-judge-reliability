"""
Experiment 0.3/0.4 — inspect canonical MEMERAG context schema before split construction.

Purpose:
    Validate the exact schema and context representation in the frozen canonical
    Parquet dataset before any fold construction. This script makes NO model/API
    calls and writes NO split files.

Run from:
    D:\rag-llm-judge-reliability

Command:
    python scripts\05_inspect_canonical_schema.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(r"D:\rag-llm-judge-reliability")
CANONICAL_PATH = PROJECT_ROOT / "data" / "processed" / "memerag_ext_canonical.parquet"

EXPECTED_ROWS = 1352

REQUIRED_COLUMNS = {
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


def summarize(value: Any, depth: int = 0, max_depth: int = 3) -> Any:
    """Return a bounded, type-focused representation without exposing full text."""
    if depth >= max_depth:
        return f"<{type(value).__name__}>"

    if isinstance(value, dict):
        return {
            str(k): summarize(v, depth + 1, max_depth)
            for k, v in list(value.items())[:20]
        }

    if isinstance(value, list):
        return [
            summarize(v, depth + 1, max_depth)
            for v in value[:10]
        ]

    if isinstance(value, tuple):
        return [
            summarize(v, depth + 1, max_depth)
            for v in value[:10]
        ]

    if isinstance(value, (str, int, float, bool)) or value is None:
        if isinstance(value, str):
            return {
                "type": "str",
                "length": len(value),
                "preview": value[:120].replace("\n", "\\n"),
            }
        return {
            "type": type(value).__name__,
            "value": value,
        }

    return {"type": type(value).__name__}


def collect_key_paths(value: Any, prefix: str = "", max_depth: int = 5) -> set[str]:
    paths: set[str] = set()

    def walk(obj: Any, path: str, depth: int) -> None:
        if depth > max_depth:
            return

        if isinstance(obj, dict):
            for key, child in obj.items():
                key_path = f"{path}.{key}" if path else str(key)
                paths.add(key_path)
                walk(child, key_path, depth + 1)

        elif isinstance(obj, list):
            for child in obj[:10]:
                walk(child, f"{path}[]", depth + 1)

    walk(value, prefix, 0)
    return paths


def main() -> int:
    try:
        ensure_project_root()

        if not CANONICAL_PATH.exists():
            fail(f"Missing canonical dataset: {CANONICAL_PATH}")

        df = pd.read_parquet(CANONICAL_PATH, engine="pyarrow")

        print("=" * 70)
        print("CANONICAL MEMERAG-EXT SCHEMA INSPECTION")
        print("=" * 70)
        print(f"Path: {CANONICAL_PATH}")
        print(f"Rows: {len(df)}")

        if len(df) != EXPECTED_ROWS:
            fail(
                f"Canonical row count mismatch. Expected {EXPECTED_ROWS}, "
                f"observed {len(df)}."
            )

        missing = sorted(REQUIRED_COLUMNS - set(df.columns))
        if missing:
            fail(f"Canonical dataset is missing required columns: {missing}")

        print("\nColumns:")
        for column in df.columns:
            print(f"  - {column}: dtype={df[column].dtype}")

        query_counts = df.groupby(["language", "query_id"], sort=False).size()

        print("\nRows per query:")
        print(f"  Unique queries: {query_counts.shape[0]}")
        print(f"  Min rows/query: {query_counts.min()}")
        print(f"  Max rows/query: {query_counts.max()}")

        duplicate_keys = df.duplicated(
            subset=["language", "query_id", "sentence_id"],
            keep=False,
        )
        if duplicate_keys.any():
            fail("Duplicate (language, query_id, sentence_id) keys detected.")

        # Inspect one complete query from each language.
        print("\nContext schema by language:")
        seen_languages: set[str] = set()

        for idx, row in df.iterrows():
            language = str(row["language"]).upper()
            if language in seen_languages:
                continue

            raw_context = row["context_json"]
            if not isinstance(raw_context, str):
                fail(
                    f"context_json is not a string in row {idx}; "
                    f"observed type={type(raw_context).__name__}"
                )

            try:
                context = json.loads(raw_context)
            except json.JSONDecodeError as exc:
                fail(
                    f"Invalid JSON in context_json for {language}, "
                    f"query_id={row['query_id']!r}: {exc}"
                )

            print(f"\n[{language}] query_id={row['query_id']!r}")
            print("Context top-level type:", type(context).__name__)
            print("Context bounded structure:")
            print(json.dumps(summarize(context), ensure_ascii=False, indent=2))

            paths = sorted(collect_key_paths(context))
            print("Context key paths (bounded):")
            for path in paths[:100]:
                print(f"  {path}")

            seen_languages.add(language)

        print("\nGold-label distinct values:")
        for column in [
            "gold_factuality",
            "gold_relevance",
            "gold_fine_grained_factuality",
        ]:
            values = sorted(str(x) for x in df[column].dropna().unique())
            print(f"  {column}: {values}")

        print("\n" + "=" * 70)
        print("SCHEMA INSPECTION COMPLETE")
        print("=" * 70)
        print("No split files were written.")
        print(
            "Use this output to define the source-group extractor exactly from "
            "the observed context schema before constructing nested folds."
        )
        return 0

    except Exception as exc:
        print("\n" + "=" * 70)
        print("SCHEMA INSPECTION FAILED")
        print("=" * 70)
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
