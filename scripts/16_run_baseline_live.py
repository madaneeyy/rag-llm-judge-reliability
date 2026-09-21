"""
Experiment 1.2 — Full baseline live-judge runner (hosted judges).

Supported judges:
    groq_gpt_oss_120b
    gemini_3_5_flash_lite

Execution unit:
    one candidate answer sentence per request.

Recommended execution:
    python scripts\16_run_baseline_live.py --judge-id groq_gpt_oss_120b --outer-fold 0

Then repeat for folds 1..4 and for the Gemini judge.

Safety/reproducibility properties:
    - reads only the frozen canonical dataset + frozen split assignments;
    - NEVER loads or sends gold labels to the provider;
    - records the exact transmitted prompt;
    - records SHA-256 of the exact prompt;
    - records exact context text hashes;
    - records provider/model/prompt version;
    - records raw provider response;
    - records usage, latency, attempts and retry errors;
    - appends one completed record at a time and fsyncs;
    - resumes by skipping previously completed (judge, language, query, sentence);
    - uses the locked outer folds;
    - does not tune prompts or thresholds;
    - does not calculate scientific metrics.

This runner intentionally requires --judge-id and --outer-fold. That makes the
execution boundary explicit and prevents accidentally launching all calls.

Run from:
    D:\rag-llm-judge-reliability
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NoReturn

import pandas as pd
from dotenv import load_dotenv

PROJECT_ROOT = Path(r"D:\rag-llm-judge-reliability")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.prompts.baseline_judge import (
    FactualityJudgment,
    PROMPT_VERSION,
    RESPONSE_SCHEMA,
    SYSTEM_INSTRUCTION,
    format_user_input,
)


CANONICAL_PATH = PROJECT_ROOT / "data" / "processed" / "memerag_ext_canonical.parquet"
ASSIGNMENTS_PATH = PROJECT_ROOT / "splits" / "memerag_ext_nested_assignments.parquet"

RUN_DIR = PROJECT_ROOT / "experiments" / "runs" / "baseline"

JUDGES = {
    "groq_gpt_oss_120b": {
        "provider": "groq",
        "model": "openai/gpt-oss-120b",
    },
    "gemini_3_5_flash_lite": {
        "provider": "google_gemini",
        "model": "gemini-3.5-flash-lite",
    },
}

SEED = 42
OUTER_FOLDS = 5

MAX_ATTEMPTS = 3
BACKOFF_SECONDS = 2.0
TIMEOUT_SECONDS = 120.0

# Default = 30 requests/minute. This is a conservative hosted pacing value,
# not a claim about a permanent provider quota.
MIN_REQUEST_INTERVAL_SECONDS = 2.1

MAX_COMPLETION_TOKENS = 1024
MAX_OUTPUT_TOKENS = 4096


class ProviderQuotaExhausted(RuntimeError):
    """Raised when a provider reports a daily quota exhaustion.

    This is a run-level stopping condition, not an item-level judgment failure.
    The current item remains uncompleted and is therefore eligible for resume.
    """



def is_rate_limit_error(exc: Exception) -> bool:
    """Return True when the exception clearly represents an HTTP/API rate limit."""
    message = str(exc).lower()
    return (
        ("429" in message)
        or ("rate_limit" in message)
        or ("rate limit" in message)
        or ("too_many_requests" in message)
    )


def is_tpd_rate_limit_error(exc: Exception) -> bool:
    """Return True for explicit tokens-per-day exhaustion (e.g. Groq TPD)."""
    message = str(exc).lower()
    return is_rate_limit_error(exc) and (
        ("tokens per day (tpd)" in message)
        or ("tokens per day" in message)
    )


def is_gemini_rpd_rate_limit_error(exc: Exception) -> bool:
    """Return True for Gemini's explicit requests-per-day Free Tier exhaustion."""
    message = str(exc).lower()
    return is_rate_limit_error(exc) and (
        "requests per day" in message
        or "requests per day on free tier" in message
        or "rpd" in message
    )


def fail(message: str) -> NoReturn:
    raise RuntimeError(message)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--judge-id",
        required=True,
        choices=sorted(JUDGES),
        help="Exact locked judge identifier.",
    )
    parser.add_argument(
        "--outer-fold",
        required=True,
        type=int,
        choices=range(OUTER_FOLDS),
        help="Outer test fold to process (0..4).",
    )
    parser.add_argument(
        "--min-request-interval",
        type=float,
        default=MIN_REQUEST_INTERVAL_SECONDS,
        help="Minimum seconds between generation request starts.",
    )

    return parser.parse_args()


def load_data(outer_fold: int) -> pd.DataFrame:
    if not CANONICAL_PATH.exists():
        fail(f"Missing canonical dataset: {CANONICAL_PATH}")

    if not ASSIGNMENTS_PATH.exists():
        fail(f"Missing split assignments: {ASSIGNMENTS_PATH}")

    df = pd.read_parquet(CANONICAL_PATH, engine="pyarrow")
    assignments = pd.read_parquet(ASSIGNMENTS_PATH, engine="pyarrow")

    required_data = {
        "language",
        "query_id",
        "sentence_id",
        "query",
        "context_json",
        "sentence",
    }
    required_assignments = {
        "language",
        "query_id",
        "query_key",
        "outer_fold",
    }

    missing_data = sorted(required_data - set(df.columns))
    if missing_data:
        fail(f"Canonical dataset missing columns: {missing_data}")

    missing_assignments = sorted(
        required_assignments - set(assignments.columns)
    )
    if missing_assignments:
        fail(f"Split assignments missing columns: {missing_assignments}")

    assignments = assignments.copy()
    assignments["query_key"] = (
        assignments["language"].astype(str).str.upper()
        + "::"
        + assignments["query_id"].astype(str)
    )

    assignments["outer_fold"] = assignments["outer_fold"].astype(int)

    if assignments["query_key"].nunique() != len(assignments):
        fail("Split assignments contain duplicate query_key values.")

    assignment_map = assignments.set_index("query_key")["outer_fold"].to_dict()

    work = df.copy()
    work["language"] = work["language"].astype(str).str.upper()
    work["query_id"] = work["query_id"].astype(str)
    work["query_key"] = work["language"] + "::" + work["query_id"]

    work["outer_fold"] = work["query_key"].map(assignment_map)

    if work["outer_fold"].isna().any():
        missing = (
            work.loc[work["outer_fold"].isna(), "query_key"]
            .drop_duplicates()
            .tolist()
        )
        fail(
            "Canonical queries missing split assignments: "
            f"{missing[:20]}"
        )

    work["outer_fold"] = work["outer_fold"].astype(int)

    selected = (
        work[work["outer_fold"] == outer_fold]
        .sort_values(
            ["language", "query_id", "sentence_id"],
            kind="mergesort",
        )
        .reset_index(drop=True)
    )

    if selected.empty:
        fail(f"Outer fold {outer_fold} contains no sentence rows.")

    # Sanity check: all sentences for a query stay in one outer fold.
    fold_counts = (
        work.groupby("query_key")["outer_fold"]
        .nunique()
    )
    if (fold_counts > 1).any():
        fail("A query appears in multiple outer folds.")

    return selected


def context_from_json(context_json: str, query_id: str) -> list[str]:
    try:
        context = json.loads(context_json)
    except json.JSONDecodeError as exc:
        fail(f"Invalid context JSON for {query_id!r}: {exc}")

    if not isinstance(context, list) or not context:
        fail(f"Context must be a non-empty list for {query_id!r}")

    texts: list[str] = []

    for index, entry in enumerate(context):
        if not isinstance(entry, dict) or set(entry.keys()) != {"text"}:
            fail(
                f"Unexpected context schema for {query_id!r}, entry {index}"
            )

        text = entry["text"]

        if not isinstance(text, str) or not text.strip():
            fail(
                f"Invalid context text for {query_id!r}, entry {index}"
            )

        texts.append(text)

    return texts


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_completed_keys(path: Path) -> set[tuple[str, str, str, int]]:
    if not path.exists():
        return set()

    completed: set[tuple[str, str, str, int]] = set()

    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                fail(
                    f"Existing run file has invalid JSON at line {line_number}: {exc}"
                )

            if row.get("record_type") != "baseline_judgment":
                continue

            required = [
                "judge_id",
                "language",
                "query_id",
                "sentence_id",
            ]

            if any(field not in row for field in required):
                fail(
                    f"Existing baseline judgment missing checkpoint key at line "
                    f"{line_number}."
                )

            completed.add(
                (
                    str(row["judge_id"]),
                    str(row["language"]).upper(),
                    str(row["query_id"]),
                    int(row["sentence_id"]),
                )
            )

    return completed


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def parse_groq_response(response: Any) -> tuple[dict[str, str], dict[str, Any]]:
    choices = getattr(response, "choices", None)
    if not choices:
        fail("Groq returned no choices.")

    message = choices[0].message
    content = getattr(message, "content", None)

    if not isinstance(content, str) or not content.strip():
        fail("Groq returned empty final content.")

    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as exc:
        fail(f"Groq returned invalid JSON: {exc}")

    validated = FactualityJudgment.model_validate(parsed)

    usage = getattr(response, "usage", None)
    usage_dict: dict[str, Any] = {}

    if usage is not None:
        for field in [
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            "reasoning_tokens",
            "prompt_time",
            "completion_time",
            "queue_time",
            "total_time",
        ]:
            value = getattr(usage, field, None)
            if value is not None:
                usage_dict[field] = value

    return (
        {
            "verdict": validated.verdict,
            "rationale": validated.rationale.strip(),
        },
        usage_dict,
    )


def parse_gemini_response(response: Any) -> tuple[dict[str, str], dict[str, Any]]:
    # Interactions may return an incomplete status when the combined
    # thinking+output token ceiling is reached. Fail explicitly before
    # attempting JSON parsing so the execution artifact identifies the
    # provider-level truncation rather than only reporting malformed JSON.
    status = getattr(response, "status", None)
    if status is not None:
        status_text = getattr(status, "value", str(status)).strip().lower()
        if status_text == "incomplete":
            fail("Gemini Interaction returned status=incomplete before JSON validation.")

    content = getattr(response, "output_text", None)

    if not isinstance(content, str) or not content.strip():
        fail("Gemini Interaction returned empty output_text.")

    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as exc:
        fail(f"Gemini returned invalid JSON: {exc}")

    validated = FactualityJudgment.model_validate(parsed)

    usage = getattr(response, "usage", None)
    usage_dict: dict[str, Any] = {}

    if usage is not None:
        if isinstance(usage, dict):
            usage_dict = {
                str(key): value
                for key, value in usage.items()
                if value is not None
            }
        else:
            for field in [
                "input_tokens",
                "output_tokens",
                "total_tokens",
            ]:
                value = getattr(usage, field, None)
                if value is not None:
                    usage_dict[field] = value

    return (
        {
            "verdict": validated.verdict,
            "rationale": validated.rationale.strip(),
        },
        usage_dict,
    )


def call_groq(prompt: str) -> tuple[dict[str, str], dict[str, Any], Any, list[dict[str, Any]]]:
    try:
        from groq import Groq
    except ImportError as exc:
        raise RuntimeError(
            "Groq SDK missing. Install with: pip install groq"
        ) from exc

    key = os.environ.get("GROQ_API_KEY")
    if not key:
        fail("GROQ_API_KEY is not configured.")

    client = Groq(api_key=key, timeout=TIMEOUT_SECONDS)
    errors: list[dict[str, Any]] = []

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            started = time.perf_counter()

            response = client.chat.completions.create(
                model=JUDGES["groq_gpt_oss_120b"]["model"],
                messages=[
                    {
                        "role": "user",
                        "content": SYSTEM_INSTRUCTION + "\n\n" + prompt,
                    }
                ],
                reasoning_effort="medium",
                include_reasoning=False,
                max_completion_tokens=MAX_COMPLETION_TOKENS,
                seed=SEED,
                stream=False,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "rag_factuality_judgment",
                        "strict": True,
                        "schema": RESPONSE_SCHEMA,
                    },
                },
                tool_choice="none",
            )

            latency = time.perf_counter() - started
            decision, usage = parse_groq_response(response)

            return (
                decision,
                {
                    "latency_seconds": latency,
                    "usage": usage,
                    "attempt": attempt,
                },
                response,
                errors,
            )

        except Exception as exc:
            if is_tpd_rate_limit_error(exc):
                raise ProviderQuotaExhausted(
                    f"Groq daily token quota exhausted: {exc}"
                ) from exc

            errors.append(
                {
                    "attempt": attempt,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )

            if attempt == MAX_ATTEMPTS:
                break

            time.sleep(BACKOFF_SECONDS * (2 ** (attempt - 1)))

    fail(
        "Groq request failed after "
        f"{MAX_ATTEMPTS} attempts: {errors[-1]['error']}"
    )


def call_gemini(prompt: str) -> tuple[dict[str, str], dict[str, Any], Any, list[dict[str, Any]]]:
    try:
        from google import genai
    except ImportError as exc:
        raise RuntimeError(
            "Google GenAI SDK missing. Install with: pip install google-genai"
        ) from exc

    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        fail("GEMINI_API_KEY is not configured.")

    client = genai.Client(api_key=key)

    response_format = {
        "type": "text",
        "mime_type": "application/json",
        "schema": {
            "type": "object",
            "properties": {
                "verdict": {
                    "type": "string",
                    "enum": ["Supported", "Not Supported"],
                },
                "rationale": {
                    "type": "string",
                },
            },
            "required": ["verdict", "rationale"],
        },
    }

    errors: list[dict[str, Any]] = []

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            started = time.perf_counter()

            interaction = client.interactions.create(
                model=JUDGES["gemini_3_5_flash_lite"]["model"],
                input=SYSTEM_INSTRUCTION + "\n\n" + prompt,
                response_format=response_format,
                generation_config={
                    "thinking_level": "medium",
                    "max_output_tokens": MAX_OUTPUT_TOKENS,
                    "seed": SEED,
                },
                store=False,
            )

            latency = time.perf_counter() - started
            decision, usage = parse_gemini_response(interaction)

            return (
                decision,
                {
                    "latency_seconds": latency,
                    "usage": usage,
                    "attempt": attempt,
                },
                interaction,
                errors,
            )

        except Exception as exc:
            if is_gemini_rpd_rate_limit_error(exc):
                raise ProviderQuotaExhausted(
                    f"Gemini daily request quota exhausted: {exc}"
                ) from exc
            if is_tpd_rate_limit_error(exc):
                raise ProviderQuotaExhausted(
                    f"Gemini daily token quota exhausted: {exc}"
                ) from exc

            errors.append(
                {
                    "attempt": attempt,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )

            if attempt == MAX_ATTEMPTS:
                break

            time.sleep(BACKOFF_SECONDS * (2 ** (attempt - 1)))

    fail(
        "Gemini request failed after "
        f"{MAX_ATTEMPTS} attempts: {errors[-1]['error']}"
    )


def raw_response_to_jsonable(response: Any) -> Any:
    for method_name in ("model_dump", "to_json_dict"):
        method = getattr(response, method_name, None)
        if not callable(method):
            continue

        try:
            value = (
                method(mode="json")
                if method_name == "model_dump"
                else method()
            )
            json.dumps(value, ensure_ascii=False)
            return value
        except Exception:
            continue

    return {"_raw_response_repr": repr(response)}


def process(
    judge_id: str,
    outer_fold: int,
    interval: float,
) -> int:
    config = JUDGES[judge_id]
    provider = config["provider"]
    model = config["model"]

    load_dotenv(PROJECT_ROOT / ".env")

    selected = load_data(outer_fold)

    out_dir = RUN_DIR / judge_id
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / f"outer_fold_{outer_fold}.jsonl"
    manifest_path = out_dir / f"outer_fold_{outer_fold}_manifest.json"

    completed = load_completed_keys(out_path)

    print("=" * 70)
    print("FULL BASELINE LIVE RUN")
    print("=" * 70)
    print(f"Judge       : {judge_id}")
    print(f"Provider    : {provider}")
    print(f"Model       : {model}")
    print(f"Outer fold  : {outer_fold}")
    print(f"Sentence rows in fold: {len(selected)}")
    print(f"Already completed    : {len(completed)}")
    print(f"Remaining             : {len(selected) - len(completed)}")
    print(f"Prompt version        : {PROMPT_VERSION}")
    print("Gold labels loaded/sent: NO")
    print("Tools/web/retrieval   : DISABLED")
    print()

    run_started = datetime.now(timezone.utc).isoformat()

    success = 0
    failed = 0
    skipped = 0
    stopped_by_quota = False
    stop_reason: str | None = None
    last_request_started: float | None = None

    for _, row in selected.iterrows():
        language = str(row["language"]).upper()
        query_id = str(row["query_id"])
        sentence_id = int(row["sentence_id"])

        key = (judge_id, language, query_id, sentence_id)

        if key in completed:
            skipped += 1
            continue

        context_texts = context_from_json(
            str(row["context_json"]),
            query_id,
        )

        prompt = format_user_input(
            question=str(row["query"]),
            context_texts=context_texts,
            candidate_sentence=str(row["sentence"]),
        )

        prompt_hash = sha256_text(
            SYSTEM_INSTRUCTION + "\n\n" + prompt
        )

        context_hashes = [
            sha256_text(text)
            for text in context_texts
        ]

        # Enforce pacing between request starts.
        if last_request_started is not None:
            elapsed = time.perf_counter() - last_request_started
            remaining = interval - elapsed
            if remaining > 0:
                time.sleep(remaining)

        request_started = time.perf_counter()
        last_request_started = request_started

        try:
            if provider == "groq":
                decision, metadata, raw_response, retry_errors = call_groq(prompt)
            elif provider == "google_gemini":
                decision, metadata, raw_response, retry_errors = call_gemini(prompt)
            else:
                fail(f"Unsupported hosted provider: {provider}")

            record = {
                "record_type": "baseline_judgment",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "run_started_utc": run_started,
                "judge_id": judge_id,
                "provider": provider,
                "model": model,
                "prompt_version": PROMPT_VERSION,
                "seed": SEED,
                "language": language,
                "query_id": query_id,
                "sentence_id": sentence_id,
                "outer_fold": outer_fold,
                "verdict": decision["verdict"],
                "rationale": decision["rationale"],
                "request_latency_seconds": metadata["latency_seconds"],
                "attempts_used": metadata["attempt"],
                "retry_errors": retry_errors,
                "usage": metadata["usage"],
                "expected_api_cost_usd": 0.0,
                "tools_enabled": False,
                "web_search_enabled": False,
                "external_retrieval_enabled": False,
                "input": {
                    "question": str(row["query"]),
                    "context_texts": context_texts,
                    "candidate_sentence": str(row["sentence"]),
                    "exact_prompt": prompt,
                    "full_request_text_sha256": prompt_hash,
                    "context_text_sha256": context_hashes,
                },
                "raw_response": raw_response_to_jsonable(raw_response),
            }

            append_jsonl(out_path, record)
            completed.add(key)
            success += 1

            print(
                f"[{success + skipped}/{len(selected)}] "
                f"{language} q={query_id} s={sentence_id} "
                f"→ {decision['verdict']}"
            )

        except ProviderQuotaExhausted as exc:
            stopped_by_quota = True
            stop_reason = (
                "PROVIDER_GEMINI_RPD_EXHAUSTED"
                if "Gemini daily request quota exhausted" in str(exc)
                else "PROVIDER_TPD_EXHAUSTED"
            )

            event_name = (
                "provider_rpd_exhausted"
                if stop_reason == "PROVIDER_GEMINI_RPD_EXHAUSTED"
                else "provider_tpd_exhausted"
            )

            event = {
                "record_type": "baseline_run_event",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "run_started_utc": run_started,
                "event": event_name,
                "judge_id": judge_id,
                "provider": provider,
                "model": model,
                "prompt_version": PROMPT_VERSION,
                "seed": SEED,
                "outer_fold": outer_fold,
                "language": language,
                "query_id": query_id,
                "sentence_id": sentence_id,
                "message": str(exc),
                "note": (
                    "Run stopped before recording an item-level failure. "
                    "This item remains incomplete and will be retried on resume."
                ),
            }
            append_jsonl(out_path, event)

            print(
                f"[STOP] Provider daily quota exhausted at "
                f"{language} q={query_id} s={sentence_id}."
            )
            print("       Current item was NOT marked completed and will resume later.")
            break

        except Exception as exc:
            failure = {
                "record_type": "baseline_failure",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "run_started_utc": run_started,
                "judge_id": judge_id,
                "provider": provider,
                "model": model,
                "prompt_version": PROMPT_VERSION,
                "seed": SEED,
                "language": language,
                "query_id": query_id,
                "sentence_id": sentence_id,
                "outer_fold": outer_fold,
                "request_error_type": type(exc).__name__,
                "request_error": str(exc),
                "expected_api_cost_usd": 0.0,
                "tools_enabled": False,
                "web_search_enabled": False,
                "external_retrieval_enabled": False,
                "input": {
                    "question": str(row["query"]),
                    "context_texts": context_texts,
                    "candidate_sentence": str(row["sentence"]),
                    "exact_prompt": prompt,
                    "full_request_text_sha256": prompt_hash,
                    "context_text_sha256": context_hashes,
                },
            }

            append_jsonl(out_path, failure)
            failed += 1

            print(
                f"[FAIL] {language} q={query_id} s={sentence_id}: "
                f"{type(exc).__name__}: {exc}"
            )

    if stopped_by_quota:
        manifest_status = "STOPPED_PROVIDER_QUOTA"
    elif failed == 0:
        manifest_status = "PASS"
    else:
        manifest_status = "PARTIAL_FAILURE"

    manifest = {
        "experiment_id": "EXP1_2_BASELINE_LIVE",
        "status": manifest_status,
        "judge_id": judge_id,
        "provider": provider,
        "model": model,
        "prompt_version": PROMPT_VERSION,
        "seed": SEED,
        "outer_fold": outer_fold,
        "sentence_rows_in_fold": int(len(selected)),
        "successful_records_added": success,
        "failed_records_added": failed,
        "skipped_existing_records": skipped,
        "successful_records_total_after_run": len(completed),
        "remaining_incomplete_records_after_run": int(len(selected) - len(completed)),
        "stopped_by_quota": stopped_by_quota,
        "stop_reason": stop_reason,
        "expected_api_cost_usd": 0.0,
        "gold_labels_loaded_by_runner": False,
        "gold_labels_sent_to_provider": False,
        "tools_enabled": False,
        "web_search_enabled": False,
        "external_retrieval_enabled": False,
        "output_jsonl": str(out_path),
        "note": (
            "This manifest is an execution checkpoint, not a scientific "
            "evaluation result. Scientific metrics are computed only after "
            "all required judge/fold outputs pass independent validation."
        ),
    }

    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print()
    print("=" * 70)
    print("BASELINE LIVE FOLD CHECKPOINT")
    print("=" * 70)
    print(f"Added successful records: {success}")
    print(f"Added failure records   : {failed}")
    print(f"Skipped existing       : {skipped}")
    print(f"Successful total       : {len(completed)}")
    print(f"Remaining incomplete   : {len(selected) - len(completed)}")
    print(f"JSONL                  : {out_path}")
    print(f"Manifest               : {manifest_path}")
    print(
        f"Status                 : {manifest['status']}"
    )
    if stop_reason:
        print(f"Stop reason            : {stop_reason}")
    print("=" * 70)

    if stopped_by_quota:
        # Non-zero exit makes the external quota stop visible to automation,
        # while the JSONL + manifest preserve a resumable checkpoint.
        return 2
    return 0 if failed == 0 else 1


def main() -> int:
    args = parse_args()

    if args.min_request_interval < 0:
        fail("--min-request-interval must be >= 0")

    return process(
        judge_id=args.judge_id,
        outer_fold=args.outer_fold,
        interval=args.min_request_interval,
    )


if __name__ == "__main__":
    raise SystemExit(main())
