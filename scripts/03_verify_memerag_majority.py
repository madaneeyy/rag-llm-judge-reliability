from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "raw" / "memerag"
REPORT_DIR = ROOT / "reports" / "dataset_audit"

LANGUAGES = ("en", "de", "es", "fr", "hi")

EXPECTED_RAW_LABEL_COUNT = 5

LABEL_FIELDS = (
    "factuality",
    "relevance",
    "fine_grained_factuality",
)

STRUCTURAL_QUERY_FIELDS = (
    "query",
    "context",
)

STRUCTURAL_SENTENCE_FIELDS = (
    "sentence",
    "sentence_id",
)


# ============================================================
# FILE / JSONL UTILITIES
# ============================================================

def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """
    Load a JSONL file.

    Every non-empty line must contain a JSON object.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Required file does not exist:\n{path}"
        )

    records: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in '{path.name}' "
                    f"at line {line_number}:\n{exc}"
                ) from exc

            if not isinstance(record, dict):
                raise ValueError(
                    f"Expected a JSON object in '{path.name}' "
                    f"at line {line_number}, but found "
                    f"{type(record).__name__}."
                )

            records.append(record)

    return records


def find_majority_file(language: str) -> Path:
    """
    Locate the majority-vote file.

    Preferred project naming:
        en_majority.jsonl

    Backward-compatible fallback:
        en (1).jsonl
    """
    candidates = (
        DATA_DIR / f"{language}_majority.jsonl",
        DATA_DIR / f"{language} (1).jsonl",
    )

    for path in candidates:
        if path.exists():
            return path

    expected = "\n".join(
        f"  - {path}"
        for path in candidates
    )

    raise FileNotFoundError(
        f"Could not find the majority-vote file for "
        f"language '{language}'.\n\n"
        f"Expected one of:\n{expected}"
    )


# ============================================================
# INDEXING UTILITIES
# ============================================================

def index_queries(
    records: list[dict[str, Any]],
    source_name: str,
) -> dict[Any, dict[str, Any]]:
    """
    Index query records by query_id.

    Duplicate query IDs are treated as a structural error.
    """
    indexed: dict[Any, dict[str, Any]] = {}
    duplicates: list[Any] = []

    for record in records:
        if "query_id" not in record:
            raise ValueError(
                f"{source_name}: record is missing "
                "required field 'query_id'."
            )

        query_id = record["query_id"]

        if query_id in indexed:
            duplicates.append(query_id)
        else:
            indexed[query_id] = record

    if duplicates:
        raise ValueError(
            f"{source_name}: duplicate query_id values detected.\n"
            f"Examples: {duplicates[:10]}"
        )

    return indexed


def index_sentences(
    record: dict[str, Any],
    source_name: str,
) -> dict[Any, dict[str, Any]]:
    """
    Index answer sentences by sentence_id.

    MEMERAG records are expected to contain:
        answer: list[dict]
    """
    answer = record.get("answer")

    if not isinstance(answer, list):
        raise ValueError(
            f"{source_name}: expected 'answer' to be a list, "
            f"but found {type(answer).__name__}."
        )

    indexed: dict[Any, dict[str, Any]] = {}
    duplicates: list[Any] = []

    for item in answer:
        if not isinstance(item, dict):
            raise ValueError(
                f"{source_name}: every answer item must be "
                "a JSON object."
            )

        if "sentence_id" not in item:
            raise ValueError(
                f"{source_name}: sentence is missing "
                "required field 'sentence_id'."
            )

        sentence_id = item["sentence_id"]

        if sentence_id in indexed:
            duplicates.append(sentence_id)
        else:
            indexed[sentence_id] = item

    if duplicates:
        raise ValueError(
            f"{source_name}: duplicate sentence_id values "
            f"detected: {duplicates}"
        )

    return indexed


# ============================================================
# LABEL ANALYSIS
# ============================================================

def plurality_info(
    values: list[Any],
) -> tuple[list[Any], int]:
    """
    Return:
        top_labels
        top_vote_count

    Examples:

        [A, A, A, B, C]
        -> ([A], 3)

        [A, A, B, B, C]
        -> ([A, B], 2)

        [A, B, C, D, E]
        -> ([A, B, C, D, E], 1)
    """
    if not values:
        raise ValueError(
            "Cannot calculate plurality for an empty list."
        )

    counts = Counter(values)
    top_count = max(counts.values())

    top_labels = [
        label
        for label, count in counts.items()
        if count == top_count
    ]

    return top_labels, top_count


def classify_vote_structure(
    values: list[Any],
) -> str:
    """
    Classify a five-annotator vote pattern.

    Returns one of:

        strict_majority
        unique_plurality
        top_tie
    """
    top_labels, top_count = plurality_info(values)

    if len(top_labels) == 1 and top_count >= 3:
        return "strict_majority"

    if len(top_labels) == 1:
        return "unique_plurality"

    return "top_tie"


# ============================================================
# LANGUAGE VERIFICATION
# ============================================================

def verify_language(language: str) -> dict[str, Any]:
    """
    Verify one language's raw five-annotator file against
    its supplied majority-vote file.

    This function returns a result dictionary that is later
    consumed by build_report().
    """

    # --------------------------------------------------------
    # Locate files
    # --------------------------------------------------------

    raw_path = DATA_DIR / f"{language}.jsonl"
    majority_path = find_majority_file(language)

    if not raw_path.exists():
        raise FileNotFoundError(
            f"Missing raw MEMERAG file:\n{raw_path}"
        )

    # --------------------------------------------------------
    # Load files
    # --------------------------------------------------------

    raw_records = load_jsonl(raw_path)
    majority_records = load_jsonl(majority_path)

    # --------------------------------------------------------
    # Index queries
    # --------------------------------------------------------

    raw_by_query = index_queries(
        raw_records,
        raw_path.name,
    )

    majority_by_query = index_queries(
        majority_records,
        majority_path.name,
    )

    raw_query_ids = set(raw_by_query)
    majority_query_ids = set(majority_by_query)

    missing_from_majority = sorted(
        raw_query_ids - majority_query_ids,
        key=str,
    )

    missing_from_raw = sorted(
        majority_query_ids - raw_query_ids,
        key=str,
    )

    if missing_from_majority or missing_from_raw:
        raise ValueError(
            f"{language}: raw and majority query_id sets "
            "do not match.\n"
            f"Missing from majority: "
            f"{missing_from_majority[:10]}\n"
            f"Missing from raw: "
            f"{missing_from_raw[:10]}"
        )

    # --------------------------------------------------------
    # Result container
    # --------------------------------------------------------

    result: dict[str, Any] = {
        "language": language,
        "raw_file": str(raw_path),
        "majority_file": str(majority_path),
        "raw_queries": len(raw_records),
        "majority_queries": len(majority_records),
        "sentences": 0,
        "strict_majority": Counter(),
        "unique_plurality": Counter(),
        "top_ties": Counter(),
        "supplied_matches_top": Counter(),
        "supplied_not_top": Counter(),
        "label_mismatches": [],
        "structural_mismatches": [],
        "raw_label_length_errors": [],
        "anomalies": [],
    }

    # --------------------------------------------------------
    # Process queries
    # --------------------------------------------------------

    for query_id in sorted(
        raw_query_ids,
        key=str,
    ):
        raw_record = raw_by_query[query_id]
        majority_record = majority_by_query[query_id]

        # ----------------------------------------------------
        # Query-level structural checks
        # ----------------------------------------------------

        for field in STRUCTURAL_QUERY_FIELDS:
            raw_value = raw_record.get(field)
            majority_value = majority_record.get(field)

            if raw_value != majority_value:
                result["structural_mismatches"].append(
                    {
                        "level": "query",
                        "query_id": query_id,
                        "field": field,
                        "raw_value": raw_value,
                        "majority_value": majority_value,
                    }
                )

        # ----------------------------------------------------
        # Sentence indexing
        # ----------------------------------------------------

        raw_sentences = index_sentences(
            raw_record,
            f"{language} raw query_id={query_id}",
        )

        majority_sentences = index_sentences(
            majority_record,
            f"{language} majority query_id={query_id}",
        )

        raw_sentence_ids = set(raw_sentences)
        majority_sentence_ids = set(majority_sentences)

        if raw_sentence_ids != majority_sentence_ids:
            missing_from_majority = sorted(
                raw_sentence_ids - majority_sentence_ids,
                key=str,
            )

            missing_from_raw = sorted(
                majority_sentence_ids - raw_sentence_ids,
                key=str,
            )

            raise ValueError(
                f"{language}, query_id={query_id}: "
                "sentence_id sets do not match.\n"
                f"Missing from majority: "
                f"{missing_from_majority}\n"
                f"Missing from raw: "
                f"{missing_from_raw}"
            )

        # ----------------------------------------------------
        # Process sentences
        # ----------------------------------------------------

        for sentence_id in sorted(
            raw_sentence_ids,
            key=str,
        ):
            raw_item = raw_sentences[sentence_id]
            majority_item = majority_sentences[sentence_id]

            result["sentences"] += 1

            # ------------------------------------------------
            # Sentence identity checks
            # ------------------------------------------------

            for field in STRUCTURAL_SENTENCE_FIELDS:
                raw_value = raw_item.get(field)
                majority_value = majority_item.get(field)

                if raw_value != majority_value:
                    result["structural_mismatches"].append(
                        {
                            "level": "sentence",
                            "query_id": query_id,
                            "sentence_id": sentence_id,
                            "field": field,
                            "raw_value": raw_value,
                            "majority_value": majority_value,
                        }
                    )

            # ------------------------------------------------
            # Label fields
            # ------------------------------------------------

            for field in LABEL_FIELDS:
                raw_values = raw_item.get(field)
                supplied_value = majority_item.get(field)

                # Raw annotation fields must contain exactly
                # five annotator values.
                if not isinstance(raw_values, list):
                    raise ValueError(
                        f"{language}, query_id={query_id}, "
                        f"sentence_id={sentence_id}: "
                        f"raw field '{field}' must be a list."
                    )

                if len(raw_values) != EXPECTED_RAW_LABEL_COUNT:
                    result["raw_label_length_errors"].append(
                        {
                            "query_id": query_id,
                            "sentence_id": sentence_id,
                            "field": field,
                            "length": len(raw_values),
                            "values": raw_values,
                        }
                    )

                    # We cannot safely perform majority analysis
                    # for a malformed annotation list.
                    continue

                # ------------------------------------------------
                # Determine vote structure
                # ------------------------------------------------

                vote_structure = classify_vote_structure(
                    raw_values
                )

                top_labels, top_count = plurality_info(
                    raw_values
                )

                if vote_structure == "strict_majority":
                    result["strict_majority"][field] += 1

                elif vote_structure == "unique_plurality":
                    result["unique_plurality"][field] += 1

                elif vote_structure == "top_tie":
                    result["top_ties"][field] += 1

                # ------------------------------------------------
                # Compare supplied majority label to top labels
                # ------------------------------------------------

                if supplied_value in top_labels:
                    result["supplied_matches_top"][field] += 1
                else:
                    result["supplied_not_top"][field] += 1

                    result["anomalies"].append(
                        {
                            "query_id": query_id,
                            "sentence_id": sentence_id,
                            "field": field,
                            "raw_values": raw_values,
                            "top_labels": top_labels,
                            "top_count": top_count,
                            "vote_structure": vote_structure,
                            "supplied_value": supplied_value,
                        }
                    )

                # ------------------------------------------------
                # Unique-plurality disagreement
                # ------------------------------------------------

                if (
                    len(top_labels) == 1
                    and supplied_value != top_labels[0]
                ):
                    result["label_mismatches"].append(
                        {
                            "query_id": query_id,
                            "sentence_id": sentence_id,
                            "field": field,
                            "raw_values": raw_values,
                            "expected_unique_plurality": (
                                top_labels[0]
                            ),
                            "supplied_value": supplied_value,
                            "top_count": top_count,
                        }
                    )

    # --------------------------------------------------------
    # CRITICAL: explicitly return result
    # --------------------------------------------------------

    return result


# ============================================================
# REPORT GENERATION
# ============================================================

def counter_value(
    counter: Counter,
    key: str,
) -> int:
    """Return a Counter value as a normal integer."""
    return int(counter.get(key, 0))


def build_report(
    results: list[dict[str, Any]],
) -> str:
    """
    Build the human-readable Markdown verification report.
    """

    lines = [
        "# MEMERAG-EXT Raw-to-Majority Verification",
        "",
        "This report independently compares the five raw "
        "annotator labels against the supplied majority-vote "
        "files.",
        "",
        "## Definitions",
        "",
        "- **Strict majority:** one label receives at least "
        "3 of 5 votes.",
        "- **Unique plurality:** one label has the highest "
        "vote count but fewer than 3 votes.",
        "- **Top tie:** multiple labels share the highest "
        "vote count.",
        "- **Supplied-not-top:** the released majority label "
        "is not among the highest-count raw labels.",
        "",
    ]

    total_sentences = 0
    total_anomalies = 0
    total_structural_mismatches = 0
    total_length_errors = 0

    for result in results:
        language = result["language"].upper()

        total_sentences += int(
            result["sentences"]
        )

        total_anomalies += len(
            result["anomalies"]
        )

        total_structural_mismatches += len(
            result["structural_mismatches"]
        )

        total_length_errors += len(
            result["raw_label_length_errors"]
        )

        lines.extend(
            [
                f"## {language}",
                "",
                f"- Raw file: `{result['raw_file']}`",
                f"- Majority file: "
                f"`{result['majority_file']}`",
                f"- Raw queries: "
                f"{result['raw_queries']}",
                f"- Majority queries: "
                f"{result['majority_queries']}",
                f"- Sentence rows: "
                f"{result['sentences']}",
                f"- Structural mismatches: "
                f"{len(result['structural_mismatches'])}",
                f"- Raw label-length errors: "
                f"{len(result['raw_label_length_errors'])}",
                "",
            ]
        )

        for field in LABEL_FIELDS:
            lines.extend(
                [
                    f"### {field}",
                    "",
                    f"- Strict majority: "
                    f"{counter_value(result['strict_majority'], field)}",
                    f"- Unique plurality (<3 votes): "
                    f"{counter_value(result['unique_plurality'], field)}",
                    f"- Top ties: "
                    f"{counter_value(result['top_ties'], field)}",
                    f"- Supplied label is top-ranked: "
                    f"{counter_value(result['supplied_matches_top'], field)}",
                    f"- Supplied label is NOT top-ranked: "
                    f"{counter_value(result['supplied_not_top'], field)}",
                    "",
                ]
            )

        if result["label_mismatches"]:
            lines.extend(
                [
                    "### Unique-plurality mismatches",
                    "",
                ]
            )

            for item in result["label_mismatches"]:
                lines.append(
                    f"- query={item['query_id']}, "
                    f"sentence={item['sentence_id']}, "
                    f"field={item['field']}, "
                    f"raw={item['raw_values']}, "
                    f"expected="
                    f"{item['expected_unique_plurality']}, "
                    f"supplied={item['supplied_value']}, "
                    f"top_count={item['top_count']}"
                )

            lines.append("")

    # --------------------------------------------------------
    # Overall summary
    # --------------------------------------------------------

    lines.extend(
        [
            "## Overall Summary",
            "",
            f"- Languages checked: "
            f"**{len(results)}**",
            f"- Sentence rows checked: "
            f"**{total_sentences}**",
            f"- Structural mismatches: "
            f"**{total_structural_mismatches}**",
            f"- Raw label-length errors: "
            f"**{total_length_errors}**",
            f"- Supplied labels not top-ranked: "
            f"**{total_anomalies}**",
            "",
        ]
    )

    # --------------------------------------------------------
    # Decision
    # --------------------------------------------------------

    if (
        total_structural_mismatches == 0
        and total_length_errors == 0
        and total_anomalies == 0
    ):
        decision = (
            "PASS: all supplied labels are consistent with "
            "the top-ranked raw annotator labels."
        )
    elif (
        total_structural_mismatches == 0
        and total_length_errors == 0
    ):
        decision = (
            "REVIEW REQUIRED: the files are structurally "
            "consistent and contain five raw annotations per "
            "label, but some supplied labels are not among "
            "the top-ranked raw labels. These cases must be "
            "understood/documented before treating the "
            "fine-grained labels as verified gold labels."
        )
    else:
        decision = (
            "FAIL: structural or annotation-length "
            "inconsistencies were detected. Do not proceed "
            "to the experimental split stage until they "
            "are resolved."
        )

    lines.extend(
        [
            "## Decision",
            "",
            decision,
            "",
        ]
    )

    return "\n".join(lines)


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    """
    Run verification for all five MEMERAG languages.
    """

    results: list[dict[str, Any]] = []

    for language in LANGUAGES:
        print(
            f"Verifying MEMERAG language: "
            f"{language.upper()}..."
        )

        result = verify_language(language)

        # Explicit guard against accidental None returns.
        if result is None:
            raise RuntimeError(
                f"verify_language('{language}') returned None. "
                "This indicates an implementation error."
            )

        # Explicit type guard.
        if not isinstance(result, dict):
            raise TypeError(
                f"verify_language('{language}') returned "
                f"{type(result).__name__}; expected dict."
            )

        # Required field guards.
        required_result_fields = {
            "language",
            "raw_file",
            "majority_file",
            "raw_queries",
            "majority_queries",
            "sentences",
            "strict_majority",
            "unique_plurality",
            "top_ties",
            "supplied_matches_top",
            "supplied_not_top",
            "label_mismatches",
            "structural_mismatches",
            "raw_label_length_errors",
            "anomalies",
        }

        missing_fields = (
            required_result_fields
            - set(result.keys())
        )

        if missing_fields:
            raise RuntimeError(
                f"Verification result for '{language}' "
                f"is missing required fields: "
                f"{sorted(missing_fields)}"
            )

        results.append(result)

    # --------------------------------------------------------
    # Build report
    # --------------------------------------------------------

    report_text = build_report(results)

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    markdown_path = (
        REPORT_DIR
        / "memerag_majority_verification.md"
    )

    json_path = (
        REPORT_DIR
        / "memerag_majority_verification.json"
    )

    # --------------------------------------------------------
    # Save Markdown report
    # --------------------------------------------------------

    markdown_path.write_text(
        report_text,
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # Save machine-readable JSON report
    # --------------------------------------------------------

    serializable_results = []

    for result in results:
        serializable = dict(result)

        # Counter is not JSON serializable by default.
        serializable["strict_majority"] = dict(
            serializable["strict_majority"]
        )

        serializable["unique_plurality"] = dict(
            serializable["unique_plurality"]
        )

        serializable["top_ties"] = dict(
            serializable["top_ties"]
        )

        serializable["supplied_matches_top"] = dict(
            serializable["supplied_matches_top"]
        )

        serializable["supplied_not_top"] = dict(
            serializable["supplied_not_top"]
        )

        serializable_results.append(serializable)

    json_path.write_text(
        json.dumps(
            serializable_results,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # Console output
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("MEMERAG-EXT MAJORITY VERIFICATION COMPLETE")
    print("=" * 70)
    print()

    print(report_text)

    print()
    print("=" * 70)
    print("OUTPUT FILES")
    print("=" * 70)
    print(f"Markdown: {markdown_path}")
    print(f"JSON:     {json_path}")


if __name__ == "__main__":
    main()