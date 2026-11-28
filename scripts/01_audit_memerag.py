from __future__ import annotations

import json
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw" / "memerag"
REPORT_DIR = ROOT / "reports" / "dataset_audit"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

LANGUAGES = ["en", "de", "es", "fr", "hi"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path.name}, line {line_no}: {exc}"
                ) from exc

    return records


def first_present(d: dict[str, Any], keys: list[str]) -> Any:
    for key in keys:
        if key in d:
            return d[key]
    return None


def extract_sentences(record: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Handles the expected MEMERAG answer/sentence structure.

    We deliberately keep this function defensive rather than silently
    assuming a schema. If the expected fields are absent, the audit stops.
    """

    answer = record.get("answer")

    if isinstance(answer, dict):
        sentences = (
            answer.get("sentences")
            or answer.get("sentence_annotations")
            or answer.get("annotations")
        )

        if isinstance(sentences, list):
            return sentences

    if isinstance(answer, list):
        return answer

    if isinstance(record.get("sentences"), list):
        return record["sentences"]

    raise ValueError(
        "Could not locate sentence-level annotations. "
        f"Available top-level keys: {list(record.keys())}"
    )


def canonicalize(
    records: list[dict[str, Any]],
    language: str,
    source_file: str,
) -> list[dict[str, Any]]:
    rows = []

    for record_idx, record in enumerate(records):
        query_id = first_present(
            record,
            ["query_id", "question_id", "id", "sample_id"],
        )

        if query_id is None:
            raise ValueError(
                f"{source_file}: record {record_idx} has no query identifier"
            )

        question = first_present(
            record,
            ["query", "question"],
        )

        context = first_present(
            record,
            ["context", "contexts", "retrieved_context"],
        )

        answer = record.get("answer")

        sentences = extract_sentences(record)

        for local_idx, sentence in enumerate(sentences):
            if not isinstance(sentence, dict):
                raise ValueError(
                    f"{source_file}: record {record_idx}, "
                    f"sentence {local_idx} is not an object"
                )

            sentence_text = first_present(
                sentence,
                ["sentence", "text", "answer_sentence"],
            )

            factuality = first_present(
                sentence,
                [
                    "factuality",
                    "fact_label",
                    "supported",
                    "is_supported",
                ],
            )

            relevance = first_present(
                sentence,
                ["relevance", "relevance_label"],
            )

            fine_category = first_present(
                sentence,
                [
                    "fine_grained_factuality",
                    "fine_grained_category",
                    "category",
                    "error_type",
                ],
            )

            sentence_id = first_present(
                sentence,
                ["sentence_id", "id"],
            )

            if sentence_id is None:
                sentence_id = local_idx

            rows.append(
                {
                    "query_id": str(query_id),
                    "language": language,
                    "sentence_id": str(sentence_id),
                    "question": question,
                    "context": context,
                    "answer": answer,
                    "sentence": sentence_text,
                    "factuality": factuality,
                    "relevance": relevance,
                    "fine_grained_factuality": fine_category,
                    "source_file": source_file,
                }
            )

    return rows


def normalise_factuality(value: Any) -> str:
    if value is None:
        return "MISSING"

    text = str(value).strip().lower()

    mapping = {
        "supported": "Supported",
        "not supported": "Not Supported",
        "not_supported": "Not Supported",
        "unsupported": "Not Supported",
        "challenging to determine": "Challenging to determine",
        "challenging_to_determine": "Challenging to determine",
    }

    return mapping.get(text, str(value))


def audit() -> None:
    all_majority_rows = []
    report_lines = []

    report_lines.append("# MEMERAG-EXT Experiment 0 Dataset Audit")
    report_lines.append("")
    report_lines.append("This report is generated automatically.")
    report_lines.append("")

    file_hashes = {}

    # ---------------------------------------------------------
    # 1. Check required files
    # ---------------------------------------------------------

    report_lines.append("## Required files")

    for language in LANGUAGES:
        raw_path = DATA_DIR / f"{language}.jsonl"
        majority_path = DATA_DIR / f"{language}_majority.jsonl"

        if not raw_path.exists():
            raise FileNotFoundError(f"Missing raw file: {raw_path}")

        if not majority_path.exists():
            raise FileNotFoundError(f"Missing majority file: {majority_path}")

        file_hashes[raw_path.name] = sha256_file(raw_path)
        file_hashes[majority_path.name] = sha256_file(majority_path)

        report_lines.append(f"- {raw_path.name}: present")
        report_lines.append(f"- {majority_path.name}: present")

    # ---------------------------------------------------------
    # 2. Load majority files
    # ---------------------------------------------------------

    language_counts = {}
    category_counts = Counter()
    factuality_counts = Counter()
    query_ids = set()

    for language in LANGUAGES:
        path = DATA_DIR / f"{language}_majority.jsonl"

        records = load_jsonl(path)
        rows = canonicalize(
            records,
            language=language,
            source_file=path.name,
        )

        language_counts[language] = len(rows)
        all_majority_rows.extend(rows)

        for row in rows:
            query_ids.add(row["query_id"])

            factuality = normalise_factuality(row["factuality"])
            factuality_counts[factuality] += 1

            category = row["fine_grained_factuality"]
            category = (
                str(category).strip()
                if category is not None
                else "MISSING"
            )

            category_counts[category] += 1

    # ---------------------------------------------------------
    # 3. Basic counts
    # ---------------------------------------------------------

    report_lines.append("")
    report_lines.append("## Majority-vote counts")
    report_lines.append("")

    for language, count in language_counts.items():
        report_lines.append(f"- {language}: {count}")

    report_lines.append("")
    report_lines.append(
        f"- total unique sentence rows loaded: {len(all_majority_rows)}"
    )
    report_lines.append(
        f"- unique query IDs: {len(query_ids)}"
    )

    # ---------------------------------------------------------
    # 4. Duplicate detection
    # ---------------------------------------------------------

    sentence_keys = [
        (
            row["language"],
            row["query_id"],
            row["sentence_id"],
        )
        for row in all_majority_rows
    ]

    duplicate_counts = Counter(sentence_keys)
    duplicates = {
        key: count
        for key, count in duplicate_counts.items()
        if count > 1
    }

    report_lines.append("")
    report_lines.append("## Duplicate audit")
    report_lines.append("")
    report_lines.append(
        f"- duplicate sentence keys: {len(duplicates)}"
    )

    # ---------------------------------------------------------
    # 5. Missing values
    # ---------------------------------------------------------

    important_fields = [
        "query_id",
        "sentence_id",
        "question",
        "context",
        "sentence",
        "factuality",
        "fine_grained_factuality",
    ]

    report_lines.append("")
    report_lines.append("## Missing-value audit")
    report_lines.append("")

    for field in important_fields:
        missing = sum(
            row.get(field) is None
            or str(row.get(field)).strip() == ""
            for row in all_majority_rows
        )

        report_lines.append(
            f"- {field}: {missing} missing"
        )

    # ---------------------------------------------------------
    # 6. Factuality labels
    # ---------------------------------------------------------

    report_lines.append("")
    report_lines.append("## Factuality distribution")
    report_lines.append("")

    for label, count in factuality_counts.most_common():
        report_lines.append(f"- {label}: {count}")

    # ---------------------------------------------------------
    # 7. Fine-grained categories
    # ---------------------------------------------------------

    report_lines.append("")
    report_lines.append("## Fine-grained factuality distribution")
    report_lines.append("")

    for category, count in category_counts.most_common():
        report_lines.append(f"- {category}: {count}")

    # ---------------------------------------------------------
    # 8. Primary categories
    # ---------------------------------------------------------

    report_lines.append("")
    report_lines.append("## Primary failure strata")
    report_lines.append("")

    primary_categories = [
        "Adds new information",
        "Contradiction",
    ]

    for category in primary_categories:
        count = category_counts.get(category, 0)
        report_lines.append(
            f"- {category}: N={count}"
        )

    # ---------------------------------------------------------
    # 9. Exploratory categories
    # ---------------------------------------------------------

    report_lines.append("")
    report_lines.append("## Exploratory failure strata")
    report_lines.append("")

    exploratory_categories = [
        "Wrong reasoning",
        "Mis-referencing",
        "Nuance shift",
        "Opinion as fact",
        "Other mistake",
    ]

    for category in exploratory_categories:
        count = category_counts.get(category, 0)
        report_lines.append(
            f"- {category}: N={count}"
        )

    # ---------------------------------------------------------
    # 10. File hashes
    # ---------------------------------------------------------

    report_lines.append("")
    report_lines.append("## SHA-256 file hashes")
    report_lines.append("")

    for filename, digest in sorted(file_hashes.items()):
        report_lines.append(f"- `{filename}`: `{digest}`")

    # ---------------------------------------------------------
    # 11. Save report
    # ---------------------------------------------------------

    report_path = REPORT_DIR / "memerag_experiment0_audit.md"
    report_path.write_text(
        "\n".join(report_lines),
        encoding="utf-8",
    )

    print("\n".join(report_lines))
    print("")
    print(f"Audit report written to: {report_path}")


if __name__ == "__main__":
    audit()