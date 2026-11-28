"""Independent audit of the completed Groq GPT-OSS-120B baseline, outer fold 3.

Run from:
    <PROJECT_ROOT>

No API calls are made and no scientific metrics are computed.
The audit distinguishes final prediction completeness from append-only historical
failure/event records preserved in the JSONL.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, NoReturn

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CANONICAL_PATH = PROJECT_ROOT / "data" / "processed" / "memerag_ext_canonical.parquet"
ASSIGNMENTS_PATH = PROJECT_ROOT / "splits" / "memerag_ext_nested_assignments.parquet"
RUN_DIR = PROJECT_ROOT / "experiments" / "runs" / "baseline" / "groq_gpt_oss_120b"
OUTPUT_JSONL = RUN_DIR / "outer_fold_3.jsonl"
MANIFEST_PATH = RUN_DIR / "outer_fold_3_manifest.json"
REPORT_DIR = PROJECT_ROOT / "reports" / "baseline"
REPORT_JSON = REPORT_DIR / "groq_gpt_oss_120b_outer_fold_3_independent_audit.json"
REPORT_MD = REPORT_DIR / "groq_gpt_oss_120b_outer_fold_3_independent_audit.md"

EXPECTED = {
    "experiment_id": "EXP1_2_BASELINE_LIVE",
    "status": "PASS",
    "judge_id": "groq_gpt_oss_120b",
    "provider": "groq",
    "model": "openai/gpt-oss-120b",
    "prompt_version": "baseline-factuality-v1",
    "seed": 42,
    "outer_fold": 3,
    "sentence_rows": 261,
    "gold_labels_loaded_by_runner": False,
    "gold_labels_sent_to_provider": False,
    "tools_enabled": False,
    "web_search_enabled": False,
    "external_retrieval_enabled": False,
    "expected_api_cost_usd": 0.0,
}
EXPECTED_LANGUAGES = {"DE", "EN", "ES", "FR", "HI"}
FORBIDDEN_GOLD_KEYS = {
    "gold_factuality", "gold_relevance", "gold_fine_grained_factuality",
    "raw_factuality_json", "raw_relevance_json", "raw_fine_grained_factuality_json",
}
REQUIRED_TOP = {
    "record_type", "timestamp_utc", "run_started_utc", "judge_id", "provider",
    "model", "prompt_version", "seed", "language", "query_id", "sentence_id",
    "outer_fold", "verdict", "rationale", "request_latency_seconds", "attempts_used",
    "retry_errors", "usage", "expected_api_cost_usd", "tools_enabled",
    "web_search_enabled", "external_retrieval_enabled", "input", "raw_response",
}
REQUIRED_INPUT = {
    "question", "context_texts", "candidate_sentence", "exact_prompt",
    "full_request_text_sha256", "context_text_sha256",
}


def fail(message: str) -> NoReturn:
    raise RuntimeError(message)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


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
                fail(f"Invalid JSONL at line {line_no}: {exc}")
            if not isinstance(obj, dict):
                fail(f"JSONL line {line_no} is not an object")
            rows.append(obj)
    return rows


def nested_gold_scan(obj: Any, path: str = "$") -> list[str]:
    found: list[str] = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            key_norm = str(key).strip().lower()
            if key_norm in FORBIDDEN_GOLD_KEYS or key_norm.startswith("gold_"):
                found.append(f"{path}.{key}")
            found.extend(nested_gold_scan(value, f"{path}.{key}"))
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            found.extend(nested_gold_scan(value, f"{path}[{i}]"))
    return found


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
            fail(f"Unexpected context schema for {query_id!r}, entry {i}")
        text = entry["text"]
        if not isinstance(text, str) or not text.strip():
            fail(f"Invalid context text for {query_id!r}, entry {i}")
        texts.append(text)
    return texts


def is_iso(value: Any) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
        return True
    except ValueError:
        return False


def load_expected_fold() -> pd.DataFrame:
    for path in (CANONICAL_PATH, ASSIGNMENTS_PATH):
        if not path.exists():
            fail(f"Missing frozen input: {path}")
    canonical = pd.read_parquet(CANONICAL_PATH, engine="pyarrow")
    assignments = pd.read_parquet(ASSIGNMENTS_PATH, engine="pyarrow")
    required_c = {"language", "query_id", "sentence_id", "query", "context_json", "sentence"}
    required_a = {"language", "query_id", "outer_fold"}
    missing = sorted(required_c - set(canonical.columns))
    if missing:
        fail(f"Canonical dataset missing columns: {missing}")
    missing = sorted(required_a - set(assignments.columns))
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
        fail("Duplicate query_key values in assignments")
    mapping = assignments.set_index("query_key")["outer_fold"].to_dict()
    canonical["query_key"] = canonical["language"] + "::" + canonical["query_id"]
    canonical["outer_fold"] = canonical["query_key"].map(mapping)
    if canonical["outer_fold"].isna().any():
        fail("Some canonical queries lack an outer-fold assignment")
    selected = (
        canonical[canonical["outer_fold"].astype(int) == EXPECTED["outer_fold"]]
        .sort_values(["language", "query_id", "sentence_id"], kind="mergesort")
        .reset_index(drop=True)
    )
    if len(selected) != EXPECTED["sentence_rows"]:
        fail(f"Frozen Fold 3 row count mismatch: expected 261, observed {len(selected)}")
    return selected


def load_prompt_helpers():
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    try:
        from src.prompts.baseline_judge import PROMPT_VERSION, SYSTEM_INSTRUCTION, format_user_input
    except Exception as exc:
        fail(f"Could not import locked prompt module: {type(exc).__name__}: {exc}")
    if PROMPT_VERSION != EXPECTED["prompt_version"]:
        fail(f"Prompt version mismatch: {PROMPT_VERSION!r}")
    return SYSTEM_INSTRUCTION, format_user_input


def audit() -> dict[str, Any]:
    manifest = load_json(MANIFEST_PATH)
    records = read_jsonl(OUTPUT_JSONL)
    expected_df = load_expected_fold()
    system_instruction, format_user_input = load_prompt_helpers()
    checks: dict[str, str] = {}

    # Manifest identity and final completeness. Added/skipped are invocation-local.
    for key, expected in EXPECTED.items():
        actual = manifest.get("sentence_rows_in_fold") if key == "sentence_rows" else manifest.get(key)
        if actual != expected:
            fail(f"Manifest mismatch for {key}: expected {expected!r}, observed {actual!r}")

    required_manifest = {
        "successful_records_added", "failed_records_added", "skipped_existing_records",
        "successful_records_total_after_run", "remaining_incomplete_records_after_run",
        "stopped_by_quota", "stop_reason", "output_jsonl", "note",
    }
    missing = sorted(required_manifest - set(manifest))
    if missing:
        fail(f"Manifest missing required fields: {missing}")

    added = manifest["successful_records_added"]
    skipped = manifest["skipped_existing_records"]
    failed_added = manifest["failed_records_added"]
    total_after = manifest["successful_records_total_after_run"]
    remaining = manifest["remaining_incomplete_records_after_run"]

    if not isinstance(added, int) or not 0 <= added <= 261:
        fail(f"Invalid successful_records_added: {added!r}")
    if not isinstance(skipped, int) or not 0 <= skipped <= 261:
        fail(f"Invalid skipped_existing_records: {skipped!r}")
    if failed_added != 0:
        fail(f"failed_records_added must be 0; observed {failed_added}")
    if total_after != 261 or remaining != 0:
        fail(f"Final manifest completeness mismatch: total={total_after}, remaining={remaining}")
    if added + skipped != 261:
        fail(f"Checkpoint accounting mismatch: added {added} + skipped {skipped} != 261")
    if manifest["stopped_by_quota"] is not False or manifest["stop_reason"] is not None:
        fail("Completed Groq Fold 3 manifest has an unexpected stop condition")
    checks["manifest"] = "PASS"

    expected_lookup = {
        (str(r["language"]).upper(), str(r["query_id"]), int(r["sentence_id"])): r
        for r in expected_df.to_dict(orient="records")
    }
    expected_keys = set(expected_lookup)

    physical_types: dict[str, int] = {}
    judgment_keys: set[tuple[str, str, int]] = set()
    judgment_count = failure_count = event_count = 0
    language_set: set[str] = set()
    gold_hits: list[str] = []

    for idx, record in enumerate(records, start=1):
        rt = str(record.get("record_type"))
        physical_types[rt] = physical_types.get(rt, 0) + 1
        gold_hits.extend(f"record[{idx}]:{p}" for p in nested_gold_scan(record))

        if rt == "baseline_run_event":
            event_count += 1
            continue
        if rt == "baseline_failure":
            failure_count += 1
            continue
        if rt != "baseline_judgment":
            fail(f"Unexpected record_type at record {idx}: {rt!r}")

        judgment_count += 1
        missing = sorted(REQUIRED_TOP - set(record))
        if missing:
            fail(f"Record {idx} missing fields: {missing}")

        language = str(record["language"]).upper()
        query_id = str(record["query_id"])
        sentence_id = int(record["sentence_id"])
        language_set.add(language)
        key = (language, query_id, sentence_id)

        if key in judgment_keys:
            fail(f"Duplicate final judgment key: {key}")
        judgment_keys.add(key)
        if key not in expected_lookup:
            fail(f"Unexpected judgment key: {key}")

        if record["judge_id"] != EXPECTED["judge_id"]:
            fail(f"Record {idx} judge_id mismatch")
        if record["provider"] != EXPECTED["provider"]:
            fail(f"Record {idx} provider mismatch")
        if record["model"] != EXPECTED["model"]:
            fail(f"Record {idx} model mismatch")
        if record["prompt_version"] != EXPECTED["prompt_version"]:
            fail(f"Record {idx} prompt_version mismatch")
        if record["seed"] != EXPECTED["seed"]:
            fail(f"Record {idx} seed mismatch")
        if int(record["outer_fold"]) != EXPECTED["outer_fold"]:
            fail(f"Record {idx} outer_fold mismatch")
        if record["expected_api_cost_usd"] != 0.0:
            fail(f"Record {idx} expected_api_cost_usd mismatch")

        for flag in ("tools_enabled", "web_search_enabled", "external_retrieval_enabled"):
            if record.get(flag) is not False:
                fail(f"Record {idx} {flag} must be False")

        if record["verdict"] not in {"Supported", "Not Supported"}:
            fail(f"Record {idx} invalid verdict: {record['verdict']!r}")
        if not isinstance(record["rationale"], str) or not record["rationale"].strip():
            fail(f"Record {idx} empty rationale")
        if not is_iso(record["timestamp_utc"]) or not is_iso(record["run_started_utc"]):
            fail(f"Record {idx} invalid timestamps")
        if not isinstance(record["attempts_used"], int) or not 1 <= record["attempts_used"] <= 3:
            fail(f"Record {idx} invalid attempts_used: {record['attempts_used']!r}")
        if not isinstance(record["retry_errors"], list):
            fail(f"Record {idx} retry_errors must be a list")
        if not isinstance(record["usage"], dict):
            fail(f"Record {idx} usage must be a dict")
        if record["raw_response"] is None:
            fail(f"Record {idx} missing raw_response")
        latency = record["request_latency_seconds"]
        if not isinstance(latency, (int, float)) or float(latency) <= 0:
            fail(f"Record {idx} invalid request latency")

        inp = record["input"]
        if not isinstance(inp, dict):
            fail(f"Record {idx} input must be an object")
        missing_input = sorted(REQUIRED_INPUT - set(inp))
        if missing_input:
            fail(f"Record {idx} input missing fields: {missing_input}")

        source = expected_lookup[key]
        expected_question = str(source["query"])
        expected_sentence = str(source["sentence"])
        expected_contexts = parse_context(str(source["context_json"]), query_id)

        # Exact reconstruction follows scripts/16_run_baseline_live.py.
        if inp["question"] != expected_question:
            fail(f"Record {idx} question mismatch for {key}")
        if inp["candidate_sentence"] != expected_sentence:
            fail(f"Record {idx} candidate_sentence mismatch for {key}")
        if inp["context_texts"] != expected_contexts:
            fail(f"Record {idx} context_texts mismatch for {key}")

        expected_prompt = format_user_input(
            question=expected_question,
            context_texts=expected_contexts,
            candidate_sentence=expected_sentence,
        )
        if inp["exact_prompt"] != expected_prompt:
            fail(f"Record {idx} exact_prompt mismatch for {key}")

        expected_prompt_hash = sha256_text(system_instruction + "\n\n" + expected_prompt)
        if inp["full_request_text_sha256"] != expected_prompt_hash:
            fail(f"Record {idx} full_request_text_sha256 mismatch for {key}")

        expected_context_hashes = [sha256_text(t) for t in expected_contexts]
        if inp["context_text_sha256"] != expected_context_hashes:
            fail(f"Record {idx} context_text_sha256 mismatch for {key}")

    if judgment_count != 261:
        fail(f"Expected 261 baseline judgments; observed {judgment_count}")
    if judgment_keys != expected_keys:
        missing = sorted(expected_keys - judgment_keys)
        extra = sorted(judgment_keys - expected_keys)
        fail(f"Frozen-key mismatch: missing={missing[:20]}, extra={extra[:20]}")
    if gold_hits:
        fail(f"Gold-derived keys found in artifact: {gold_hits[:20]}")
    if language_set != EXPECTED_LANGUAGES:
        fail(f"Language coverage mismatch: observed {sorted(language_set)}")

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
        "experiment_id": "EXP1_2_BASELINE_LIVE_GROQ_FOLD3_AUDIT",
        "judge_id": EXPECTED["judge_id"],
        "provider": EXPECTED["provider"],
        "model": EXPECTED["model"],
        "outer_fold": EXPECTED["outer_fold"],
        "physical_jsonl_records": len(records),
        "successful_judgments": judgment_count,
        "historical_failures": failure_count,
        "historical_run_events": event_count,
        "languages": sorted(language_set),
        "record_types": physical_types,
        "jsonl_sha256": sha256_file(OUTPUT_JSONL),
        "jsonl_bytes": OUTPUT_JSONL.stat().st_size,
        "manifest_sha256": sha256_file(MANIFEST_PATH),
        "jsonl_path": str(OUTPUT_JSONL),
        "manifest_path": str(MANIFEST_PATH),
        "checks": checks,
        "checkpoint_accounting": {
            "successful_records_added_this_run": added,
            "skipped_existing_records_this_run": skipped,
            "failed_records_added_this_run": failed_added,
            "successful_records_total_after_run": total_after,
            "remaining_incomplete_after_run": remaining,
        },
        "scientific_metrics_computed": False,
        "gold_nonleakage_note": (
            "No gold-derived fields were found in the stored JSONL records, and the manifest records "
            "gold_labels_loaded_by_runner=false and gold_labels_sent_to_provider=false. This is an "
            "artifact/runner-level check, not cryptographic proof of provider-side content."
        ),
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    REPORT_MD.write_text(
        "\n".join([
            "# Groq GPT-OSS-120B — Fold 3 Independent Audit",
            "",
            f"- Status: **{result['status']}**",
            f"- Physical JSONL records: **{result['physical_jsonl_records']}**",
            f"- Successful judgments: **{result['successful_judgments']}**",
            f"- Historical failures: **{result['historical_failures']}**",
            f"- Historical run events: **{result['historical_run_events']}**",
            f"- Languages: {', '.join(result['languages'])}",
            f"- JSONL SHA-256: `{result['jsonl_sha256']}`",
            f"- JSONL bytes: **{result['jsonl_bytes']}**",
            "",
            "## Integrity checks",
            "",
            *[f"- {k}: **{v}**" for k, v in checks.items()],
            "",
            "## Checkpoint accounting",
            "",
            f"- Added this run: **{added}**",
            f"- Skipped existing this run: **{skipped}**",
            f"- Failed added this run: **{failed_added}**",
            f"- Successful total after run: **{total_after}**",
            f"- Remaining incomplete: **{remaining}**",
            "",
            result["gold_nonleakage_note"],
            "",
            "**Scientific metrics were not computed.**",
            "",
        ]),
        encoding="utf-8",
    )
    return result


def main() -> int:
    try:
        if Path.cwd().resolve() != PROJECT_ROOT.resolve():
            fail(f"Run from project root: {PROJECT_ROOT}")
        result = audit()
        print("=" * 76)
        print("GROQ GPT-OSS-120B — FOLD 3 INDEPENDENT AUDIT")
        print("=" * 76)
        print(f"Status                 : {result['status']}")
        print(f"Physical JSONL records : {result['physical_jsonl_records']}")
        print(f"Successful judgments   : {result['successful_judgments']}")
        print(f"Historical failures    : {result['historical_failures']}")
        print(f"Historical run events  : {result['historical_run_events']}")
        print(f"Languages              : {', '.join(result['languages'])}")
        print(f"JSONL SHA-256          : {result['jsonl_sha256']}")
        print(f"JSONL bytes            : {result['jsonl_bytes']}")
        print(f"Audit JSON             : {REPORT_JSON}")
        print(f"Audit Markdown         : {REPORT_MD}")
        print("")
        for k, v in result["checks"].items():
            print(f"  {k:34s}: {v}")
        print("")
        print("Scientific metrics computed: NO")
        print("=" * 76)
        return 0
    except Exception as exc:
        print("=" * 76)
        print("GROQ GPT-OSS-120B — FOLD 3 AUDIT FAILED")
        print("=" * 76)
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
