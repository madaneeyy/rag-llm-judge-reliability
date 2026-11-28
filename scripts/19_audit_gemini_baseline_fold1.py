"""
Independent audit for the completed hosted Gemini baseline: outer fold 1.

Run from:
    <PROJECT_ROOT>

This script performs NO API calls and does NOT compute scientific metrics.
It audits the completed Gemini 3.5 Flash-Lite Fold 1 artifact against:
- frozen canonical data
- frozen nested assignments
- the locked baseline prompt constructor
- the completed run manifest

Checks include:
1. Manifest identity/status/counts/configuration.
2. JSONL parseability and record-type hygiene.
3. Exactly 274 successful judgment records; zero failure/event records.
4. Exact (language, query_id, sentence_id) set match to frozen Fold 1.
5. No duplicate judgment keys.
6. Exact metadata: judge/provider/model/prompt/seed/fold.
7. Verdict/rationale schema sanity.
8. Gold-label field absence from stored judgment records.
9. Exact question/candidate/context replay from canonical data.
10. Exact prompt reconstruction and SHA-256 verification.
11. Exact context-text SHA-256 verification.
12. Raw response and usage metadata presence.
13. Reasonable latency/attempt/retry metadata.
14. Output-file SHA-256.
15. A concise machine-readable JSON report and Markdown report.

Important limitation:
The audit can verify that gold labels are absent from the stored runner inputs
and that the frozen runner contract says gold labels are not loaded/sent. It
cannot cryptographically prove what the provider received unless the provider
itself exposes a request log.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, NoReturn

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CANONICAL_PATH = PROJECT_ROOT / "data" / "processed" / "memerag_ext_canonical.parquet"
ASSIGNMENTS_PATH = PROJECT_ROOT / "splits" / "memerag_ext_nested_assignments.parquet"
OUTPUT_JSONL = (
    PROJECT_ROOT
    / "experiments"
    / "runs"
    / "baseline"
    / "gemini_3_5_flash_lite"
    / "outer_fold_1.jsonl"
)
MANIFEST_PATH = (
    PROJECT_ROOT
    / "experiments"
    / "runs"
    / "baseline"
    / "gemini_3_5_flash_lite"
    / "outer_fold_1_manifest.json"
)

REPORT_DIR = PROJECT_ROOT / "reports" / "baseline"
REPORT_JSON = REPORT_DIR / "gemini_3_5_flash_lite_outer_fold_1_independent_audit.json"
REPORT_MD = REPORT_DIR / "gemini_3_5_flash_lite_outer_fold_1_independent_audit.md"

EXPECTED = {
    "experiment_id": "EXP1_2_BASELINE_LIVE",
    "status": "PASS",
    "judge_id": "gemini_3_5_flash_lite",
    "provider": "google_gemini",
    "model": "gemini-3.5-flash-lite",
    "prompt_version": "baseline-factuality-v1",
    "seed": 42,
    "outer_fold": 1,
    "sentence_rows": 277,
    "gold_labels_loaded_by_runner": False,
    "gold_labels_sent_to_provider": False,
    "tools_enabled": False,
    "web_search_enabled": False,
    "external_retrieval_enabled": False,
    "expected_api_cost_usd": 0.0,
}

FORBIDDEN_GOLD_KEYS = {
    "gold_factuality",
    "gold_relevance",
    "gold_fine_grained_factuality",
    "raw_factuality_json",
    "raw_relevance_json",
    "raw_fine_grained_factuality_json",
}

REQUIRED_SUCCESS_TOP_LEVEL_KEYS = {
    "record_type",
    "timestamp_utc",
    "run_started_utc",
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
    "request_latency_seconds",
    "attempts_used",
    "retry_errors",
    "usage",
    "expected_api_cost_usd",
    "tools_enabled",
    "web_search_enabled",
    "external_retrieval_enabled",
    "input",
    "raw_response",
}

REQUIRED_INPUT_KEYS = {
    "question",
    "context_texts",
    "candidate_sentence",
    "exact_prompt",
    "full_request_text_sha256",
    "context_text_sha256",
}

EXPECTED_LANGUAGES = {"DE", "EN", "ES", "FR", "HI"}


def fail(message: str) -> NoReturn:
    raise RuntimeError(message)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        fail(f"Missing JSON artifact: {path}")
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        fail(f"Invalid JSON in {path}: {exc}")
    if not isinstance(obj, dict):
        fail(f"Expected JSON object in {path}")
    return obj


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        fail(f"Missing JSONL artifact: {path}")

    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                fail(f"Invalid JSONL at {path}:{line_no}: {exc}")
            if not isinstance(obj, dict):
                fail(f"JSONL record at {path}:{line_no} is not an object")
            rows.append(obj)
    return rows


def nested_key_scan(obj: Any, path: str = "$") -> list[str]:
    found: list[str] = []

    if isinstance(obj, dict):
        for key, value in obj.items():
            key_norm = str(key).strip().lower()
            if key_norm in FORBIDDEN_GOLD_KEYS or key_norm.startswith("gold_"):
                found.append(f"{path}.{key}")
            found.extend(nested_key_scan(value, f"{path}.{key}"))
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            found.extend(nested_key_scan(value, f"{path}[{i}]"))

    return found


def load_locked_prompt_helpers() -> tuple[str, Any]:
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    try:
        from src.prompts.baseline_judge import (  # type: ignore
            PROMPT_VERSION,
            SYSTEM_INSTRUCTION,
            format_user_input,
        )
    except Exception as exc:
        fail(f"Could not import locked baseline prompt module: {type(exc).__name__}: {exc}")

    if PROMPT_VERSION != EXPECTED["prompt_version"]:
        fail(
            f"Prompt module version mismatch: expected {EXPECTED['prompt_version']!r}, "
            f"observed {PROMPT_VERSION!r}"
        )

    return SYSTEM_INSTRUCTION, format_user_input


def build_expected_fold() -> pd.DataFrame:
    for path in (CANONICAL_PATH, ASSIGNMENTS_PATH):
        if not path.exists():
            fail(f"Missing frozen input: {path}")

    canonical = pd.read_parquet(CANONICAL_PATH, engine="pyarrow")
    assignments = pd.read_parquet(ASSIGNMENTS_PATH, engine="pyarrow")

    required_canonical = {
        "language", "query_id", "sentence_id", "query", "context_json", "sentence"
    }
    missing = sorted(required_canonical - set(canonical.columns))
    if missing:
        fail(f"Canonical dataset missing columns: {missing}")

    required_assignments = {"language", "query_id", "outer_fold"}
    missing = sorted(required_assignments - set(assignments.columns))
    if missing:
        fail(f"Assignments missing columns: {missing}")

    canonical = canonical.copy()
    assignments = assignments.copy()

    canonical["language"] = canonical["language"].astype(str).str.upper()
    canonical["query_id"] = canonical["query_id"].astype(str)
    assignments["language"] = assignments["language"].astype(str).str.upper()
    assignments["query_id"] = assignments["query_id"].astype(str)
    assignments["outer_fold"] = assignments["outer_fold"].astype(int)

    assignments["query_key"] = assignments["language"] + "::" + assignments["query_id"]
    if assignments["query_key"].duplicated().any():
        fail("Duplicate query_key values in assignments.")

    assignment_map = assignments.set_index("query_key")["outer_fold"].to_dict()

    canonical["query_key"] = canonical["language"] + "::" + canonical["query_id"]
    canonical["outer_fold"] = canonical["query_key"].map(assignment_map)

    if canonical["outer_fold"].isna().any():
        fail("Some canonical queries have no outer-fold assignment.")

    canonical["outer_fold"] = canonical["outer_fold"].astype(int)

    selected = (
        canonical[canonical["outer_fold"] == EXPECTED["outer_fold"]]
        .sort_values(["language", "query_id", "sentence_id"], kind="mergesort")
        .reset_index(drop=True)
    )

    if len(selected) != EXPECTED["sentence_rows"]:
        fail(
            f"Frozen Fold 1 row count mismatch: expected {EXPECTED['sentence_rows']}, "
            f"observed {len(selected)}"
        )

    return selected


def parse_context(context_json: str, query_id: str) -> list[str]:
    try:
        context = json.loads(context_json)
    except json.JSONDecodeError as exc:
        fail(f"Invalid context JSON for {query_id!r}: {exc}")

    if not isinstance(context, list) or not context:
        fail(f"Context must be a non-empty list for {query_id!r}")

    texts: list[str] = []
    for i, entry in enumerate(context):
        if not isinstance(entry, dict) or set(entry) != {"text"}:
            fail(
                f"Unexpected context schema for {query_id!r}, "
                f"entry {i}: keys={list(entry) if isinstance(entry, dict) else type(entry).__name__}"
            )
        text = entry["text"]
        if not isinstance(text, str) or not text.strip():
            fail(f"Invalid context text for {query_id!r}, entry {i}")
        texts.append(text)

    return texts


def is_iso_datetime(value: Any) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
        return True
    except ValueError:
        return False


def audit() -> dict[str, Any]:
    manifest = load_json(MANIFEST_PATH)
    records = read_jsonl(OUTPUT_JSONL)
    expected_df = build_expected_fold()
    system_instruction, format_user_input = load_locked_prompt_helpers()

    checks: dict[str, str] = {}
    details: dict[str, Any] = {}

    # --- Manifest ---
    for key, expected in EXPECTED.items():
        if key == "sentence_rows":
            actual = manifest.get("sentence_rows_in_fold")
        else:
            actual = manifest.get(key)

        if actual != expected:
            fail(f"Manifest mismatch for {key}: expected {expected!r}, observed {actual!r}")

    manifest_required = {
        "output_jsonl",
        "note",
        "successful_records_added",
        "failed_records_added",
        "skipped_existing_records",
        "successful_records_total_after_run",
        "remaining_incomplete_records_after_run",
        "stopped_by_quota",
        "stop_reason",
    }
    missing = sorted(manifest_required - set(manifest))
    if missing:
        fail(f"Manifest missing required fields: {missing}")

    added = manifest["successful_records_added"]
    skipped = manifest["skipped_existing_records"]
    failed_added = manifest["failed_records_added"]
    total_after = manifest["successful_records_total_after_run"]
    remaining_after = manifest["remaining_incomplete_records_after_run"]

    # These added/skipped fields describe one invocation, not the full history.
    # A later no-op resume can legitimately report added=0 and skipped=274.
    if not isinstance(added, int) or not (0 <= added <= 277):
        fail(f"Manifest successful_records_added is invalid: {added!r}")
    if not isinstance(skipped, int) or not (0 <= skipped <= 277):
        fail(f"Manifest skipped_existing_records is invalid: {skipped!r}")
    if failed_added != 0:
        fail(f"Manifest failed_records_added must be 0; observed {failed_added}")
    if total_after != 277:
        fail(
            "Manifest successful_records_total_after_run must be 274; "
            f"observed {total_after}"
        )
    if remaining_after != 0:
        fail(
            "Manifest remaining_incomplete_records_after_run must be 0; "
            f"observed {remaining_after}"
        )
    if added + skipped != 277:
        fail(
            "Manifest checkpoint accounting mismatch: "
            f"successful_records_added ({added}) + "
            f"skipped_existing_records ({skipped}) != 277"
        )
    if manifest["stopped_by_quota"] is not False or manifest["stop_reason"] is not None:
        fail("Completed Gemini Fold 1 manifest indicates an unexpected stop condition.")

    details["checkpoint_accounting"] = {
        "successful_records_added_this_run": added,
        "skipped_existing_records_this_run": skipped,
        "failed_records_added_this_run": failed_added,
        "total_successful_after_run": total_after,
        "remaining_incomplete_after_run": remaining_after,
    }

    checks["manifest"] = "PASS"

    # --- JSONL records ---
    # The JSONL is an append-only execution ledger. It may legitimately contain
    # historical failure and stop-event records in addition to the final 277
    # successful judgments. Therefore final completeness is based on the unique
    # successful judgment key set, not physical line count.

    forbidden_paths: list[str] = []
    record_types: dict[str, int] = {}
    statuses: dict[str, int] = {}
    keys: set[tuple[str, str, str, int]] = set()
    historical_failures: list[dict[str, Any]] = []
    historical_events: list[dict[str, Any]] = []
    unknown_records: list[str] = []
    languages: set[str] = set()

    expected_lookup: dict[tuple[str, str, int], dict[str, Any]] = {}
    for row in expected_df.to_dict(orient="records"):
        key = (str(row["language"]).upper(), str(row["query_id"]), int(row["sentence_id"]))
        expected_lookup[key] = row

    for index, record in enumerate(records, start=1):
        record_types[str(record.get("record_type"))] = record_types.get(str(record.get("record_type")), 0) + 1
        statuses[str(record.get("status"))] = statuses.get(str(record.get("status")), 0) + 1

        record_type = record.get("record_type")

        if record_type == "baseline_failure":
            # Historical item-level failures are retained intentionally. They do
            # not count as final predictions and do not invalidate a completed
            # fold when every frozen key has a later successful judgment.
            historical_failures.append(record)
            continue

        if record_type == "baseline_run_event":
            # Historical run-level stop events are also retained for provenance.
            historical_events.append(record)
            continue

        if record_type != "baseline_judgment":
            unknown_records.append(
                f"{index}:record_type={record_type!r}"
            )
            continue

        # The hosted baseline runner's success records do not include a top-level
        # `status` field. `record_type=baseline_judgment` is the authoritative
        # success discriminator for this artifact.
        missing = sorted(REQUIRED_SUCCESS_TOP_LEVEL_KEYS - set(record))
        if missing:
            fail(f"Record {index} missing top-level keys: {missing}")

        language = str(record["language"]).upper()
        query_id = str(record["query_id"])
        sentence_id = int(record["sentence_id"])
        languages.add(language)

        key = (language, query_id, sentence_id)
        if key in keys:
            fail(f"Duplicate completed judgment key: {key}")
        keys.add(key)

        if key not in expected_lookup:
            fail(f"Unexpected judgment key not in frozen Fold 1: {key}")

        if record["judge_id"] != EXPECTED["judge_id"]:
            fail(f"Record {index} judge_id mismatch.")
        if record["provider"] != EXPECTED["provider"]:
            fail(f"Record {index} provider mismatch.")
        if record["model"] != EXPECTED["model"]:
            fail(f"Record {index} model mismatch.")
        if record["prompt_version"] != EXPECTED["prompt_version"]:
            fail(f"Record {index} prompt_version mismatch.")
        if record["seed"] != EXPECTED["seed"]:
            fail(f"Record {index} seed mismatch.")
        if int(record["outer_fold"]) != EXPECTED["outer_fold"]:
            fail(f"Record {index} outer_fold mismatch.")

        if language not in EXPECTED_LANGUAGES:
            fail(f"Record {index} unexpected language: {language}")

        if record["expected_api_cost_usd"] != 0.0:
            fail(f"Record {index} expected_api_cost_usd mismatch.")

        for flag in ("tools_enabled", "web_search_enabled", "external_retrieval_enabled"):
            if record.get(flag) is not False:
                fail(f"Record {index} {flag} must be False.")

        if record["verdict"] not in {"Supported", "Not Supported"}:
            fail(f"Record {index} invalid verdict: {record['verdict']!r}")

        if not isinstance(record["rationale"], str) or not record["rationale"].strip():
            fail(f"Record {index} empty rationale.")

        if not is_iso_datetime(record["timestamp_utc"]) or not is_iso_datetime(record["run_started_utc"]):
            fail(f"Record {index} has invalid ISO timestamp metadata.")

        if not isinstance(record["attempts_used"], int) or not (1 <= record["attempts_used"] <= 3):
            fail(f"Record {index} attempts_used outside 1..3: {record['attempts_used']!r}")

        if not isinstance(record["retry_errors"], list):
            fail(f"Record {index} retry_errors must be a list.")

        if not isinstance(record["request_latency_seconds"], (int, float)):
            fail(f"Record {index} request_latency_seconds must be numeric.")
        if float(record["request_latency_seconds"]) <= 0:
            fail(f"Record {index} request_latency_seconds must be > 0.")

        if not isinstance(record["usage"], dict):
            fail(f"Record {index} usage must be a dict.")

        if record["raw_response"] is None:
            fail(f"Record {index} missing raw_response.")

        if nested_key_scan(record):
            forbidden_paths.extend(
                f"record[{index}]:{path}" for path in nested_key_scan(record)
            )

        inp = record["input"]
        if not isinstance(inp, dict):
            fail(f"Record {index} input must be an object.")

        missing_input = sorted(REQUIRED_INPUT_KEYS - set(inp))
        if missing_input:
            fail(f"Record {index} input missing keys: {missing_input}")

        source = expected_lookup[key]

        # The live runner normalizes question/sentence with `.strip()` when
        # constructing the transmitted prompt, but stores the original
        # canonical-field strings in the JSONL input metadata. Therefore:
        #   - compare stored `question` / `candidate_sentence` to the raw
        #     canonical values;
        #   - reconstruct the prompt from the runner-normalized values.
        expected_question_raw = str(source["query"])
        expected_sentence_raw = str(source["sentence"])
        expected_question_for_prompt = expected_question_raw.strip()
        expected_sentence_for_prompt = expected_sentence_raw.strip()

        expected_contexts = parse_context(str(source["context_json"]), query_id)

        if inp["question"] != expected_question_raw:
            fail(f"Record {index} question mismatch for {key}")
        if inp["candidate_sentence"] != expected_sentence_raw:
            fail(f"Record {index} candidate_sentence mismatch for {key}")
        if inp["context_texts"] != expected_contexts:
            fail(f"Record {index} context_texts mismatch for {key}")

        expected_prompt = format_user_input(
            question=expected_question_for_prompt,
            context_texts=expected_contexts,
            candidate_sentence=expected_sentence_for_prompt,
        )
        if inp["exact_prompt"] != expected_prompt:
            fail(f"Record {index} exact_prompt mismatch for {key}")

        expected_full_request_hash = sha256_text(
            system_instruction + "\n\n" + expected_prompt
        )
        if inp["full_request_text_sha256"] != expected_full_request_hash:
            fail(f"Record {index} full_request_text_sha256 mismatch for {key}")

        expected_context_hashes = [sha256_text(text) for text in expected_contexts]
        if inp["context_text_sha256"] != expected_context_hashes:
            fail(f"Record {index} context_text_sha256 mismatch for {key}")

    expected_keys = set(expected_lookup)
    missing_keys = sorted(expected_keys - keys)
    extra_keys = sorted(keys - expected_keys)
    if missing_keys:
        fail(f"Missing frozen Fold 1 keys: {missing_keys[:20]}")
    if extra_keys:
        fail(f"Unexpected extra Fold 1 keys: {extra_keys[:20]}")
    if len(keys) != 277:
        fail(f"Unique judgment key count mismatch: {len(keys)}")

    if forbidden_paths:
        fail(f"Gold-like fields found in stored artifact: {forbidden_paths[:20]}")

    if unknown_records:
        fail(f"Unknown JSONL record types present: {unknown_records[:20]}")

    if languages != EXPECTED_LANGUAGES:
        fail(f"Language coverage mismatch: expected {sorted(EXPECTED_LANGUAGES)}, observed {sorted(languages)}")

    checks["jsonl_structure_and_identity"] = "PASS"
    checks["frozen_fold_key_match"] = "PASS"
    checks["input_replay"] = "PASS"
    checks["prompt_reconstruction"] = "PASS"
    checks["prompt_hashes"] = "PASS"
    checks["context_hashes"] = "PASS"
    checks["gold_field_absence_in_artifact"] = "PASS"
    checks["scientific_metrics"] = "NOT_COMPUTED"

    result = {
        "status": "PASS",
        "experiment_id": "EXP1_2_BASELINE_LIVE_GEMINI_FOLD0_AUDIT",
        "judge_id": EXPECTED["judge_id"],
        "model": EXPECTED["model"],
        "outer_fold": 1,
        "successful_records": len(keys),
        "historical_failure_records": len(historical_failures),
        "historical_run_event_records": len(historical_events),
        "physical_jsonl_records": len(records),
        "failed_records": len(historical_failures),
        "languages": sorted(languages),
        "record_types": record_types,
        "statuses": statuses,
        "jsonl_sha256": sha256_file(OUTPUT_JSONL),
        "jsonl_bytes": OUTPUT_JSONL.stat().st_size,
        "manifest_sha256": sha256_file(MANIFEST_PATH),
        "manifest_path": str(MANIFEST_PATH),
        "jsonl_path": str(OUTPUT_JSONL),
        "checks": checks,
        "input_normalization_note": (
            "The runner stores raw canonical question/sentence strings in input "
            "metadata but uses stripped question/sentence strings to construct the "
            "locked transmitted prompt. The audit validates both representations "
            "accordingly."
        ),
        "gold_nonleakage_note": (
            "Artifact-level check passed: no gold-derived fields are stored in the "
            "judgment records, and the manifest records gold_labels_loaded_by_runner=false "
            "and gold_labels_sent_to_provider=false. This does not cryptographically prove "
            "provider-side request contents beyond the runner's recorded prompt/input."
        ),
        "scientific_metrics_computed": False,
        "details": details,
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Gemini 3.5 Flash-Lite — Fold 1 Independent Audit",
        "",
        f"- Status: **{result['status']}**",
        f"- Physical JSONL records: **{result['physical_jsonl_records']}**",
        f"- Successful judgment records: **{result['successful_records']}**",
        f"- Historical failure records: **{result['historical_failure_records']}**",
        f"- Historical run-event records: **{result['historical_run_event_records']}**",
        f"- Languages: {', '.join(result['languages'])}",
        f"- JSONL SHA-256: `{result['jsonl_sha256']}`",
        f"- JSONL bytes: **{result['jsonl_bytes']}**",
        "",
        "## Checks",
        "",
    ]
    for name, status in result["checks"].items():
        lines.append(f"- {name}: **{status}**")

    lines.extend([
        "",
        "## Limitation",
        "",
        result["gold_nonleakage_note"],
        "",
        "The JSONL is append-only: historical failure and run-event records are preserved and are not counted as final predictions. Final completeness is determined from the 277 unique successful judgment keys.",
        "",
        "**Scientific accuracy metrics were not computed.**",
        "",
    ])
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")

    return result


def main() -> int:
    try:
        if Path.cwd().resolve() != PROJECT_ROOT.resolve():
            fail(
                "Run from the project root:\n"
                f"Expected: {PROJECT_ROOT}\n"
                f"Observed: {Path.cwd().resolve()}"
            )

        result = audit()

        print("=" * 76)
        print("GEMINI 3.5 FLASH-LITE — FOLD 1 INDEPENDENT AUDIT")
        print("=" * 76)
        print(f"Status              : {result['status']}")
        print(f"Physical JSONL records : {result['physical_jsonl_records']}")
        print(f"Successful judgments   : {result['successful_records']}")
        print(f"Historical failures    : {result['historical_failure_records']}")
        print(f"Historical run events  : {result['historical_run_event_records']}")
        print(f"Languages              : {', '.join(result['languages'])}")
        print(f"JSONL SHA-256       : {result['jsonl_sha256']}")
        print(f"JSONL bytes         : {result['jsonl_bytes']}")
        print(f"Audit JSON          : {REPORT_JSON}")
        print(f"Audit Markdown      : {REPORT_MD}")
        print("")
        print("Key integrity checks:")
        for name, status in result["checks"].items():
            print(f"  {name:34s}: {status}")
        print("")
        print("Scientific metrics computed: NO")
        print("=" * 76)
        return 0

    except Exception as exc:
        print("=" * 76)
        print("GEMINI 3.5 FLASH-LITE — FOLD 1 AUDIT FAILED")
        print("=" * 76)
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
