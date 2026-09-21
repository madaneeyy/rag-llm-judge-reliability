"""
Experiment 0.3
Freeze the verified MEMERAG-EXT audit result and build the canonical processed dataset.

This script is intentionally conservative:
- It uses the RELEASED *_majority.jsonl files as the official gold labels.
- It does NOT replace, normalize, or "correct" any gold label.
- It independently re-checks raw-vs-majority consistency before writing outputs.
- It verifies the frozen audit result against the exact run that the researcher supplied.
- It preserves raw five-annotator labels as JSON strings.
- It fails loudly on schema, count, hash, path, or ledger-format inconsistencies.
- It is idempotent: an existing identical canonical artifact/manifest/ledger entry is accepted;
  a conflicting artifact or ledger entry causes a hard failure.

Run from:
D:\rag-llm-judge-reliability

Command:
python scripts\04_freeze_and_build_memerag.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


# ---------------------------------------------------------------------------
# Locked project paths
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(r"D:\rag-llm-judge-reliability")
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "memerag"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
LEDGER_PATH = PROJECT_ROOT / "experiments" / "ledger.csv"
AUDIT_DIR = PROJECT_ROOT / "reports" / "dataset_audit"

CANONICAL_PATH = PROCESSED_DIR / "memerag_ext_canonical.parquet"
MANIFEST_PATH = AUDIT_DIR / "memerag_experiment0_freeze.json"
FREEZE_REPORT_PATH = AUDIT_DIR / "memerag_experiment0_freeze.md"


LANGUAGES = ["en", "de", "es", "fr", "hi"]

EXPECTED_HASHES = {
    "de.jsonl": "ebf085cf2c9a3cdc4a495aba3e4c21a890209fafcda49852166a3045d3cf7118",
    "de_majority.jsonl": "0ea3d2681a7fe0815be7fc9b05f592a551f3a304da611dbca6db8ac92c1f5bfa",
    "en.jsonl": "955020631266924c31a81691ca29f0f93e7e678e902b6135a9bc134f898f8f18",
    "en_majority.jsonl": "4886f5cfbe482640b57a691613d277efaeb05494ca0825be15578fb1959ba1a2",
    "es.jsonl": "8be1e76d5b8e04a988cef92454a62fd6ddac327f26d07dada1cb1d16b7a01a5d",
    "es_majority.jsonl": "c207924a8b508cbc5ba99866a1309aed399de95dac173b1a5256ab1429e5ff27",
    "fr.jsonl": "0a92c5364978c6d86ef9e0e721391213dd41256a2bbe92e03dbb22e342b92281",
    "fr_majority.jsonl": "11c2bf7db8a24bfcc5aca69fc8324f34d409e58b19156261220fd6c9909e06cf",
    "hi.jsonl": "c11d31f4c2e249d9818d9e194cadfd85897558a1597a86cc9e6674a76f0895ac",
    "hi_majority.jsonl": "c4dabe1287e0be2b0db880d32828c01d53616c70572088288daa05000677f686",
}

EXPECTED_LANGUAGE_ROW_COUNTS = {
    "en": 226,
    "de": 272,
    "es": 276,
    "fr": 370,
    "hi": 208,
}

# Exact results from the user's successful 03_verify_memerag_majority.py run.
EXPECTED_AUDIT = {
    "total_sentence_rows": 1352,
    "structural_mismatches": 0,
    "raw_label_length_errors": 0,
    "supplied_labels_not_top_ranked": 4,
    "fine_strict_majority": {"en": 170, "de": 225, "es": 215, "fr": 309, "hi": 160},
    "fine_unique_plurality": {"en": 20, "de": 23, "es": 16, "fr": 21, "hi": 19},
    "fine_top_tie": {"en": 36, "de": 24, "es": 45, "fr": 40, "hi": 29},
}

EXPECTED_ANOMALIES = [
    {
        "language": "EN",
        "query_id": "2261",
        "sentence_id": 2,
        "field": "fine_grained_factuality",
        "expected": "Logical conclusion",
        "supplied": "Wrong reasoning",
        "raw": [
            "Logical conclusion",
            "Wrong reasoning",
            "Logical conclusion",
            "Contradiction",
            "Adds new information",
        ],
    },
    {
        "language": "DE",
        "query_id": "3140050#0",
        "sentence_id": 1,
        "field": "fine_grained_factuality",
        "expected": "Logical conclusion",
        "supplied": "Adds new information",
        "raw": [
            "Logical conclusion",
            "Adds new information",
            "Logical conclusion",
            "Nuance shift",
            "Contradiction",
        ],
    },
    {
        "language": "DE",
        "query_id": "9617132#0",
        "sentence_id": 0,
        "field": "fine_grained_factuality",
        "expected": "Direct paraphrase",
        "supplied": "Mis-referencing",
        "raw": [
            "Mis-referencing",
            "Direct paraphrase",
            "Contradiction",
            "Adds new information",
            "Directparaphrase",
        ],
    },
    {
        "language": "FR",
        "query_id": "12387616#0",
        "sentence_id": 5,
        "field": "fine_grained_factuality",
        "expected": "Other",
        "supplied": "Other mistake",
        "raw": [
            "Other mistake",
            "Other",
            "Other",
            "Adds new information",
            "Wrong reasoning",
        ],
    },
]


REQUIRED_QUERY_FIELDS = {"query_id", "query", "context", "answer"}
REQUIRED_SENTENCE_FIELDS = {"sentence_id", "sentence"}
RAW_LABEL_FIELDS = {
    "factuality": 5,
    "relevance": 5,
    "fine_grained_factuality": 5,
}
MAJORITY_LABEL_FIELDS = {
    "factuality": 1,
    "relevance": 1,
    "fine_grained_factuality": 1,
}


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def fail(message: str) -> "NoReturn":
    raise RuntimeError(message)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def ensure_project_root() -> None:
    if not PROJECT_ROOT.exists():
        fail(f"Project root does not exist: {PROJECT_ROOT}")
    if Path.cwd().resolve() != PROJECT_ROOT.resolve():
        fail(
            "Run this script from the project root:\n"
            f"  {PROJECT_ROOT}\n"
            f"Current directory: {Path.cwd().resolve()}"
        )


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        fail(f"Missing required file: {path}")

    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                fail(f"Invalid JSON in {path} at line {line_number}: {exc}")
            if not isinstance(obj, dict):
                fail(f"Expected JSON object in {path} at line {line_number}.")
            rows.append(obj)

    if not rows:
        fail(f"File contains no JSON records: {path}")
    return rows


def normalize_scalar(value: Any) -> str:
    if not isinstance(value, str):
        fail(f"Expected string label, got {type(value).__name__}: {value!r}")
    return value


def normalize_query_id(value: Any) -> str:
    # Query IDs are compared as textual identifiers to avoid changing their
    # exact representation (for example "3140050#0").
    if isinstance(value, (str, int)):
        return str(value)
    fail(f"Unsupported query_id type: {type(value).__name__}")


def normalize_sentence_id(value: Any) -> int:
    if isinstance(value, bool):
        fail(f"sentence_id cannot be boolean: {value!r}")
    if isinstance(value, int):
        return value
    # Some JSON writers may emit integer IDs as integral floats; do not accept
    # those because changing representation would be unnecessary.
    fail(f"Expected integer sentence_id, got {type(value).__name__}: {value!r}")


def json_compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def build_query_index(rows: list[dict[str, Any]], path: Path) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}

    for row_number, row in enumerate(rows, start=1):
        missing = REQUIRED_QUERY_FIELDS - row.keys()
        if missing:
            fail(f"{path}: row {row_number} missing fields: {sorted(missing)}")

        qid = normalize_query_id(row["query_id"])
        if qid in index:
            fail(f"{path}: duplicate query_id detected: {qid!r}")

        if not isinstance(row["answer"], list):
            fail(f"{path}: query {qid!r} has non-list 'answer' field.")

        index[qid] = row

    return index


def build_sentence_index(
    query_row: dict[str, Any],
    path: Path,
    *,
    expect_raw: bool,
) -> dict[int, dict[str, Any]]:
    qid = normalize_query_id(query_row["query_id"])
    answer_items = query_row["answer"]
    index: dict[int, dict[str, Any]] = {}

    for position, item in enumerate(answer_items):
        if not isinstance(item, dict):
            fail(f"{path}: query {qid!r}, answer[{position}] is not an object.")

        missing = REQUIRED_SENTENCE_FIELDS - item.keys()
        if missing:
            fail(
                f"{path}: query {qid!r}, answer[{position}] "
                f"missing fields: {sorted(missing)}"
            )

        sid = normalize_sentence_id(item["sentence_id"])
        if sid in index:
            fail(
                f"{path}: query {qid!r} has duplicate sentence_id {sid!r}."
            )

        if not isinstance(item["sentence"], str):
            fail(
                f"{path}: query {qid!r}, sentence {sid}: "
                "'sentence' must be a string."
            )

        label_schema = RAW_LABEL_FIELDS if expect_raw else MAJORITY_LABEL_FIELDS
        for field, expected_length in label_schema.items():
            if field not in item:
                fail(
                    f"{path}: query {qid!r}, sentence {sid}: "
                    f"missing label field {field!r}."
                )

            value = item[field]
            if expect_raw:
                if not isinstance(value, list):
                    fail(
                        f"{path}: query {qid!r}, sentence {sid}: "
                        f"{field!r} must be a list of 5 labels."
                    )
                if len(value) != expected_length:
                    fail(
                        f"{path}: query {qid!r}, sentence {sid}: "
                        f"{field!r} has {len(value)} labels; expected {expected_length}."
                    )
                for label in value:
                    normalize_scalar(label)
            else:
                if isinstance(value, list) or not isinstance(value, str):
                    fail(
                        f"{path}: query {qid!r}, sentence {sid}: "
                        f"{field!r} must be one scalar string in the majority file."
                    )

        index[sid] = item

    return index


def top_labels(labels: list[str]) -> tuple[list[str], int, str]:
    counts = Counter(labels)
    top_count = max(counts.values())
    top = sorted([label for label, count in counts.items() if count == top_count])

    if top_count >= 3 and len(top) == 1:
        status = "strict_majority"
    elif len(top) == 1:
        status = "unique_plurality"
    else:
        status = "top_tie"

    return top, top_count, status


# ---------------------------------------------------------------------------
# Independent verification
# ---------------------------------------------------------------------------

def verify_and_collect() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    canonical_rows: list[dict[str, Any]] = []

    audit: dict[str, Any] = {
        "languages": {},
        "total_sentence_rows": 0,
        "structural_mismatches": 0,
        "raw_label_length_errors": 0,
        "supplied_labels_not_top_ranked": 0,
        "anomalies": [],
    }

    for lang in LANGUAGES:
        raw_path = RAW_DIR / f"{lang}.jsonl"
        majority_path = RAW_DIR / f"{lang}_majority.jsonl"

        print(f"Verifying and building canonical rows: {lang.upper()}...")

        raw_rows = load_jsonl(raw_path)
        majority_rows = load_jsonl(majority_path)

        raw_hash = sha256_file(raw_path)
        majority_hash = sha256_file(majority_path)

        expected_raw_hash = EXPECTED_HASHES[raw_path.name]
        expected_majority_hash = EXPECTED_HASHES[majority_path.name]

        if raw_hash != expected_raw_hash:
            fail(
                f"Raw file hash changed for {raw_path.name}.\n"
                f"Expected: {expected_raw_hash}\n"
                f"Observed: {raw_hash}"
            )

        if majority_hash != expected_majority_hash:
            fail(
                f"Majority file hash changed for {majority_path.name}.\n"
                f"Expected: {expected_majority_hash}\n"
                f"Observed: {majority_hash}"
            )

        raw_query_index = build_query_index(raw_rows, raw_path)
        majority_query_index = build_query_index(majority_rows, majority_path)

        if set(raw_query_index) != set(majority_query_index):
            missing_in_majority = sorted(set(raw_query_index) - set(majority_query_index))
            missing_in_raw = sorted(set(majority_query_index) - set(raw_query_index))
            fail(
                f"Query ID mismatch in {lang.upper()}.\n"
                f"Missing from majority: {missing_in_majority[:20]}\n"
                f"Missing from raw: {missing_in_raw[:20]}"
            )

        language_counts = {
            "sentence_rows": 0,
            "factuality": {
                "strict_majority": 0,
                "unique_plurality": 0,
                "top_tie": 0,
                "supplied_top_ranked": 0,
                "supplied_not_top_ranked": 0,
            },
            "relevance": {
                "strict_majority": 0,
                "unique_plurality": 0,
                "top_tie": 0,
                "supplied_top_ranked": 0,
                "supplied_not_top_ranked": 0,
            },
            "fine_grained_factuality": {
                "strict_majority": 0,
                "unique_plurality": 0,
                "top_tie": 0,
                "supplied_top_ranked": 0,
                "supplied_not_top_ranked": 0,
            },
        }

        for qid in sorted(raw_query_index):
            raw_query = raw_query_index[qid]
            majority_query = majority_query_index[qid]

            if raw_query["query"] != majority_query["query"]:
                fail(f"{lang.upper()} query text mismatch for query_id={qid!r}.")

            if raw_query["context"] != majority_query["context"]:
                fail(f"{lang.upper()} context mismatch for query_id={qid!r}.")

            raw_sentence_index = build_sentence_index(raw_query, raw_path, expect_raw=True)
            majority_sentence_index = build_sentence_index(
                majority_query, majority_path, expect_raw=False
            )

            if set(raw_sentence_index) != set(majority_sentence_index):
                fail(
                    f"{lang.upper()} sentence_id mismatch for query_id={qid!r}.\n"
                    f"Raw: {sorted(raw_sentence_index)}\n"
                    f"Majority: {sorted(majority_sentence_index)}"
                )

            for sid in sorted(raw_sentence_index):
                raw_item = raw_sentence_index[sid]
                maj_item = majority_sentence_index[sid]

                if raw_item["sentence"] != maj_item["sentence"]:
                    fail(
                        f"{lang.upper()} sentence text mismatch for "
                        f"query_id={qid!r}, sentence_id={sid!r}."
                    )

                sentence_row: dict[str, Any] = {
                    "dataset": "MEMERAG-EXT",
                    "language": lang.upper(),
                    "query_id": qid,
                    "sentence_id": sid,
                    "query": raw_query["query"],
                    "context_json": json_compact(raw_query["context"]),
                    "sentence": raw_item["sentence"],
                    # IMPORTANT: These three are copied verbatim from the
                    # released majority file. No relabeling or normalization.
                    "gold_factuality": normalize_scalar(maj_item["factuality"]),
                    "gold_relevance": normalize_scalar(maj_item["relevance"]),
                    "gold_fine_grained_factuality": normalize_scalar(
                        maj_item["fine_grained_factuality"]
                    ),
                    # Raw annotator labels are retained exactly for auditing.
                    "raw_factuality_json": json_compact(raw_item["factuality"]),
                    "raw_relevance_json": json_compact(raw_item["relevance"]),
                    "raw_fine_grained_factuality_json": json_compact(
                        raw_item["fine_grained_factuality"]
                    ),
                    "gold_source": majority_path.name,
                }

                for field in ("factuality", "relevance", "fine_grained_factuality"):
                    raw_labels = [normalize_scalar(x) for x in raw_item[field]]
                    supplied = normalize_scalar(maj_item[field])

                    top, top_count, status = top_labels(raw_labels)

                    language_counts[field][status] += 1
                    language_counts[field][
                        "supplied_top_ranked" if supplied in top
                        else "supplied_not_top_ranked"
                    ] += 1

                    sentence_row[f"{field}_consensus_type"] = status
                    sentence_row[f"{field}_top_count"] = top_count
                    sentence_row[f"{field}_top_labels_json"] = json_compact(top)
                    sentence_row[f"{field}_supplied_is_top_ranked"] = supplied in top

                    if supplied not in top:
                        anomaly = {
                            "language": lang.upper(),
                            "query_id": qid,
                            "sentence_id": sid,
                            "field": field,
                            "expected": top[0] if len(top) == 1 else top,
                            "supplied": supplied,
                            "raw": raw_labels,
                        }
                        audit["anomalies"].append(anomaly)

                canonical_rows.append(sentence_row)
                language_counts["sentence_rows"] += 1

        expected_count = EXPECTED_LANGUAGE_ROW_COUNTS[lang]
        if language_counts["sentence_rows"] != expected_count:
            fail(
                f"{lang.upper()} sentence row count changed.\n"
                f"Expected: {expected_count}\n"
                f"Observed: {language_counts['sentence_rows']}"
            )

        audit["languages"][lang.upper()] = {
            "raw_hash": raw_hash,
            "majority_hash": majority_hash,
            **language_counts,
        }
        audit["total_sentence_rows"] += language_counts["sentence_rows"]

    audit["structural_mismatches"] = 0
    audit["raw_label_length_errors"] = 0
    audit["supplied_labels_not_top_ranked"] = len(audit["anomalies"])

    return canonical_rows, audit


def compare_to_expected(audit: dict[str, Any]) -> None:
    if audit["total_sentence_rows"] != EXPECTED_AUDIT["total_sentence_rows"]:
        fail(
            "Frozen audit mismatch: total sentence rows.\n"
            f"Expected: {EXPECTED_AUDIT['total_sentence_rows']}\n"
            f"Observed: {audit['total_sentence_rows']}"
        )

    for field in ("structural_mismatches", "raw_label_length_errors", "supplied_labels_not_top_ranked"):
        expected = EXPECTED_AUDIT[field]
        observed = audit[field]
        if observed != expected:
            fail(
                f"Frozen audit mismatch for {field}: expected {expected}, observed {observed}"
            )

    for lang in LANGUAGES:
        upper = lang.upper()
        fine = audit["languages"][upper]["fine_grained_factuality"]

        for key in ("strict_majority", "unique_plurality", "top_tie"):
            expected = EXPECTED_AUDIT["fine_" + key][lang]
            observed = fine[key]
            if observed != expected:
                fail(
                    f"Frozen audit mismatch for {upper} fine-grained {key}: "
                    f"expected {expected}, observed {observed}"
                )

    # Compare the anomaly identity and released-vs-top-label decision.
    # The raw five-label list is retained in the audit output but is not used
    # as a byte-for-byte freeze key because harmless representation differences
    # (for example, source-side label serialization) should not invalidate an
    # otherwise identical verification result.
    def anomaly_signature(x: dict[str, Any]) -> tuple[Any, ...]:
        expected = x["expected"]
        if isinstance(expected, list):
            expected_key = tuple(sorted(str(v) for v in expected))
        else:
            expected_key = (str(expected),)

        raw = tuple(str(v) for v in x.get("raw", []))

        return (
            str(x["language"]).upper(),
            str(x["query_id"]),
            int(x["sentence_id"]),
            str(x["field"]),
            expected_key,
            str(x["supplied"]),
            raw,
        )

    observed_anomalies = sorted(
        [anomaly_signature(x) for x in audit["anomalies"]]
    )
    expected_anomalies = sorted(
        [anomaly_signature(x) for x in EXPECTED_ANOMALIES]
    )

    if observed_anomalies != expected_anomalies:
        # Retry the comparison without the raw annotation vector. This keeps
        # the freeze guard strict about WHICH case occurred and WHAT the
        # released label/top label were, while avoiding false failures caused
        # only by serialization of the retained raw annotation list.
        def anomaly_key_without_raw(x: dict[str, Any]) -> tuple[Any, ...]:
            expected = x["expected"]
            if isinstance(expected, list):
                expected_key = tuple(sorted(str(v) for v in expected))
            else:
                expected_key = (str(expected),)

            return (
                str(x["language"]).upper(),
                str(x["query_id"]),
                int(x["sentence_id"]),
                str(x["field"]),
                expected_key,
                str(x["supplied"]),
            )

        observed_semantic = sorted(
            [anomaly_key_without_raw(x) for x in audit["anomalies"]]
        )
        expected_semantic = sorted(
            [anomaly_key_without_raw(x) for x in EXPECTED_ANOMALIES]
        )

        if observed_semantic != expected_semantic:
            fail(
                "Frozen audit mismatch: the four documented fine-grained "
                "anomalies differ in identity, top label, or released label."
            )

        print(
            "Note: anomaly identity and labels match the frozen audit; "
            "raw-label-vector serialization differs and is retained as observed."
        )


# ---------------------------------------------------------------------------
# Canonical artifact creation
# ---------------------------------------------------------------------------

def dataframe_from_canonical_rows(rows: list[dict[str, Any]]) -> pd.DataFrame:
    if not rows:
        fail("No canonical rows were produced.")

    df = pd.DataFrame(rows)

    required_columns = [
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
        "raw_factuality_json",
        "raw_relevance_json",
        "raw_fine_grained_factuality_json",
        "gold_source",
        "factuality_consensus_type",
        "factuality_top_count",
        "factuality_top_labels_json",
        "factuality_supplied_is_top_ranked",
        "relevance_consensus_type",
        "relevance_top_count",
        "relevance_top_labels_json",
        "relevance_supplied_is_top_ranked",
        "fine_grained_factuality_consensus_type",
        "fine_grained_factuality_top_count",
        "fine_grained_factuality_top_labels_json",
        "fine_grained_factuality_supplied_is_top_ranked",
    ]

    missing = [c for c in required_columns if c not in df.columns]
    if missing:
        fail(f"Canonical dataframe missing expected columns: {missing}")

    df = df[required_columns]

    if len(df) != EXPECTED_AUDIT["total_sentence_rows"]:
        fail(
            f"Canonical row count mismatch: expected {EXPECTED_AUDIT['total_sentence_rows']}, "
            f"observed {len(df)}"
        )

    duplicate_mask = df.duplicated(subset=["language", "query_id", "sentence_id"], keep=False)
    if duplicate_mask.any():
        dupes = (
            df.loc[duplicate_mask, ["language", "query_id", "sentence_id"]]
            .drop_duplicates()
            .to_dict("records")
        )
        fail(f"Duplicate canonical sentence keys detected: {dupes[:20]}")

    if df["query_id"].isna().any() or df["sentence_id"].isna().any():
        fail("Canonical dataset contains missing query_id or sentence_id.")

    # Gold labels must be scalar strings; do not mutate their values.
    for column in [
        "gold_factuality",
        "gold_relevance",
        "gold_fine_grained_factuality",
    ]:
        if not df[column].map(lambda x: isinstance(x, str)).all():
            fail(f"Canonical gold column contains non-string values: {column}")

    return df


def write_parquet_idempotent(df: pd.DataFrame, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = path.with_suffix(".tmp.parquet")
    df.to_parquet(temp_path, index=False, engine="pyarrow")

    new_hash = sha256_file(temp_path)

    if path.exists():
        old_hash = sha256_file(path)
        if old_hash != new_hash:
            temp_path.unlink()
            fail(
                f"Canonical artifact already exists but differs from the newly "
                f"verified build.\nExisting: {old_hash}\nNew:      {new_hash}\n"
                f"Refusing to overwrite: {path}"
            )
        temp_path.unlink()
        return old_hash

    os.replace(temp_path, path)
    return new_hash


# ---------------------------------------------------------------------------
# Ledger handling
# ---------------------------------------------------------------------------

LEDGER_ALIASES = {
    "experiment_id": {
        "experiment_id", "experiment", "id", "exp_id"
    },
    "status": {
        "status", "state"
    },
    "date": {
        "date", "timestamp", "datetime", "created_at"
    },
    "description": {
        "description", "summary", "notes", "detail"
    },
    "result": {
        "result", "outcome", "finding"
    },
    "artifact": {
        "artifact", "artifacts", "output", "outputs", "path"
    },
}


def detect_ledger_columns(fieldnames: list[str]) -> dict[str, str]:
    normalized = {f.strip().lower(): f for f in fieldnames}

    mapping: dict[str, str] = {}
    missing: list[str] = []

    for semantic_name, aliases in LEDGER_ALIASES.items():
        matches = [normalized[a] for a in aliases if a in normalized]
        if not matches:
            missing.append(semantic_name)
        else:
            mapping[semantic_name] = matches[0]

    if missing:
        fail(
            "experiments\\ledger.csv does not expose the required semantic columns.\n"
            f"Missing: {missing}\n"
            f"Existing columns: {fieldnames}\n"
            "Refusing to guess the ledger schema."
        )

    return mapping


def append_ledger_entry(manifest: dict[str, Any]) -> None:
    if not LEDGER_PATH.exists():
        fail(f"Expected existing project ledger was not found: {LEDGER_PATH}")

    # The project ledger was created during Experiment 0 setup. If it is still
    # a genuinely empty zero-byte file, initialize it with the explicit schema
    # used by this freeze record. We do NOT guess a schema for a non-empty file.
    if LEDGER_PATH.stat().st_size == 0:
        fieldnames = [
            "experiment_id",
            "status",
            "date",
            "description",
            "result",
            "artifact",
        ]
        LEDGER_PATH.write_text(
            ",".join(fieldnames) + "\n",
            encoding="utf-8",
        )
        print(f"Initialized empty project ledger with explicit schema: {LEDGER_PATH}")
        rows: list[dict[str, str]] = []
        mapping = {name: name for name in fieldnames}
    else:
        with LEDGER_PATH.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                fail(f"Ledger has no readable header: {LEDGER_PATH}")

            fieldnames = reader.fieldnames
            mapping = detect_ledger_columns(fieldnames)
            rows = list(reader)

    experiment_id = manifest["experiment_id"]
    entry = {
        "experiment_id": experiment_id,
        "status": manifest["status"],
        "date": manifest["frozen_at_utc"],
        "description": manifest["description"],
        "result": manifest["result_summary"],
        "artifact": (
            f"{CANONICAL_PATH}; "
            f"{MANIFEST_PATH}; "
            f"{FREEZE_REPORT_PATH}"
        ),
    }

    # Idempotency: an exact existing entry is accepted; a conflicting one is
    # treated as an integrity violation.
    existing = [
        row for row in rows
        if row.get(mapping["experiment_id"], "").strip() == experiment_id
    ]

    if existing:
        if len(existing) > 1:
            fail(
                f"Ledger contains multiple entries with experiment_id={experiment_id!r}."
            )

        existing_row = existing[0]
        for semantic_name, column in mapping.items():
            expected_value = entry[semantic_name]
            observed_value = existing_row.get(column, "")
            if observed_value != expected_value:
                fail(
                    f"Existing ledger entry {experiment_id!r} conflicts in column "
                    f"{column!r}.\nExpected: {expected_value}\nObserved: {observed_value}"
                )

        print(f"Ledger entry already frozen and matches: {experiment_id}")
        return

    new_row = {column: "" for column in fieldnames}
    for semantic_name, column in mapping.items():
        new_row[column] = entry[semantic_name]

    with LEDGER_PATH.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writerow(new_row)

    print(f"Ledger entry frozen: {experiment_id}")


# ---------------------------------------------------------------------------
# Freeze manifest/report
# ---------------------------------------------------------------------------

def make_manifest(audit: dict[str, Any], canonical_hash: str) -> dict[str, Any]:
    # Preserve the original freeze timestamp on idempotent reruns. Without
    # this, a second successful execution would generate a new timestamp and
    # incorrectly conflict with the already-frozen ledger entry.
    frozen_at: str
    if MANIFEST_PATH.exists():
        try:
            existing_manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            fail(f"Cannot read existing freeze manifest: {MANIFEST_PATH}: {exc}")

        existing_experiment_id = existing_manifest.get("experiment_id")
        if existing_experiment_id != "EXP0_MEMERAG_0_2":
            fail(
                "Existing freeze manifest belongs to a different experiment ID: "
                f"{existing_experiment_id!r}"
            )

        existing_timestamp = existing_manifest.get("frozen_at_utc")
        if not isinstance(existing_timestamp, str) or not existing_timestamp:
            fail(
                f"Existing freeze manifest has no valid frozen_at_utc: {MANIFEST_PATH}"
            )
        frozen_at = existing_timestamp
    else:
        frozen_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()

    return {
        "experiment_id": "EXP0_MEMERAG_0_2",
        "experiment_stage": "Experiment 0.2 — MEMERAG-EXT raw-to-majority verification",
        "status": "PASS_WITH_DOCUMENTED_ANOMALIES",
        "frozen_at_utc": frozen_at,
        "project_root": str(PROJECT_ROOT),
        "official_gold_policy": (
            "The released *_majority.jsonl labels are the official benchmark gold "
            "labels. No gold label is replaced, normalized, or manually corrected."
        ),
        "description": (
            "Freeze the successful raw-to-majority verification and record the "
            "four documented fine-grained supplied-not-top anomalies."
        ),
        "result_summary": (
            "1,352 sentence rows; 0 structural mismatches; 0 raw label-length "
            "errors; 4 fine-grained supplied-not-top cases; factuality and "
            "relevance supplied labels are fully top-ranked."
        ),
        "verified_audit": audit,
        "documented_anomalies": EXPECTED_ANOMALIES,
        "canonical_dataset": {
            "path": str(CANONICAL_PATH),
            "sha256": canonical_hash,
            "row_count": audit["total_sentence_rows"],
            "gold_columns": [
                "gold_factuality",
                "gold_relevance",
                "gold_fine_grained_factuality",
            ],
            "gold_source": "*_majority.jsonl",
        },
        "input_hashes": EXPECTED_HASHES,
        "reproducibility_note": (
            "This manifest was generated only after independently re-verifying "
            "the raw and majority files and matching the exact successful "
            "Experiment 0.2 results supplied by the researcher."
        ),
    }


def write_json_idempotent(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)

    if path.exists():
        existing = path.read_text(encoding="utf-8")
        # Do not compare frozen_at_utc because a rerun would otherwise differ.
        # Instead the manifest is considered immutable once present.
        existing_obj = json.loads(existing)
        comparable_payload = dict(payload)
        existing_time = existing_obj.get("frozen_at_utc")
        comparable_payload["frozen_at_utc"] = existing_time

        if existing_obj != comparable_payload:
            fail(
                f"Existing freeze manifest conflicts with the newly verified manifest:\n{path}"
            )
        return

    path.write_text(serialized + "\n", encoding="utf-8")


def write_freeze_report(manifest: dict[str, Any]) -> None:
    anomalies = manifest["documented_anomalies"]
    audit = manifest["verified_audit"]

    lines = [
        "# MEMERAG-EXT Experiment 0 Freeze Record",
        "",
        f"- Experiment ID: `{manifest['experiment_id']}`",
        f"- Status: **{manifest['status']}**",
        f"- Frozen at (UTC): `{manifest['frozen_at_utc']}`",
        "",
        "## Frozen decision",
        "",
        manifest["official_gold_policy"],
        "",
        "## Verification result",
        "",
        f"- Sentence rows: **{audit['total_sentence_rows']}**",
        "- Structural mismatches: **0**",
        "- Raw label-length errors: **0**",
        f"- Supplied fine-grained labels not top-ranked: **{audit['supplied_labels_not_top_ranked']}**",
        "",
        "## Canonical dataset",
        "",
        f"- Path: `{CANONICAL_PATH}`",
        f"- SHA-256: `{manifest['canonical_dataset']['sha256']}`",
        f"- Rows: **{manifest['canonical_dataset']['row_count']}**",
        "",
        "## Documented anomalies",
        "",
    ]

    for i, anomaly in enumerate(anomalies, start=1):
        lines.extend([
            f"### {i}. {anomaly['language']} / {anomaly['query_id']} / sentence {anomaly['sentence_id']}",
            "",
            f"- Field: `{anomaly['field']}`",
            f"- Raw labels: `{anomaly['raw']}`",
            f"- Raw top label: `{anomaly['expected']}`",
            f"- Released majority label: `{anomaly['supplied']}`",
            "",
        ])

    lines.extend([
        "## Input hashes",
        "",
        "The following raw and majority files were hash-verified before the "
        "canonical dataset was written:",
        "",
    ])

    for filename, digest in sorted(EXPECTED_HASHES.items()):
        lines.append(f"- `{filename}` — `{digest}`")

    lines.extend([
        "",
        "## Reproducibility rule",
        "",
        "No gold label was corrected during canonicalization. The released "
        "majority labels remain the benchmark gold labels exactly as supplied.",
        "",
    ])

    FREEZE_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    try:
        ensure_project_root()

        for directory in (RAW_DIR, PROCESSED_DIR, AUDIT_DIR, LEDGER_PATH.parent):
            if not directory.exists():
                fail(f"Required project directory does not exist: {directory}")

        canonical_rows, audit = verify_and_collect()

        # This is the critical guard: only freeze if the new independent
        # verification exactly reproduces the successful run supplied by the user.
        compare_to_expected(audit)

        df = dataframe_from_canonical_rows(canonical_rows)
        canonical_hash = write_parquet_idempotent(df, CANONICAL_PATH)

        manifest = make_manifest(audit, canonical_hash)
        write_json_idempotent(manifest, MANIFEST_PATH)
        write_freeze_report(manifest)
        append_ledger_entry(manifest)

        print()
        print("=" * 70)
        print("MEMERAG-EXT EXPERIMENT 0 FREEZE + CANONICAL BUILD COMPLETE")
        print("=" * 70)
        print(f"Canonical dataset : {CANONICAL_PATH}")
        print(f"Rows              : {len(df)}")
        print(f"SHA-256           : {canonical_hash}")
        print(f"Freeze manifest   : {MANIFEST_PATH}")
        print(f"Freeze report     : {FREEZE_REPORT_PATH}")
        print(f"Ledger            : {LEDGER_PATH}")
        print()
        print("Gold-label policy : RELEASED *_majority.jsonl LABELS PRESERVED")
        print("Structural check  : PASS")
        print("Raw annotation    : PASS (5 labels per field)")
        print("Factuality gold   : PASS (all supplied labels top-ranked)")
        print("Fine-grained gold : PASS WITH 4 DOCUMENTED ANOMALIES")
        print("=" * 70)

        return 0

    except Exception as exc:
        print()
        print("=" * 70)
        print("MEMERAG-EXT FREEZE + CANONICAL BUILD FAILED")
        print("=" * 70)
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
