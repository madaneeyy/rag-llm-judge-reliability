"""
Experiment 1.1c — Qwen3-8B local baseline smoke test.

Purpose
-------
Validate the local Ollama/Qwen3-8B judge path before any full baseline run.

Design
------
- Exactly 5 generation requests: one deterministic example from each MEMERAG
  language in outer fold 0 (DE, EN, ES, FR, HI).
- Reads only non-gold canonical fields needed to construct the locked baseline
  prompt.
- Uses Ollama's /api/chat endpoint with JSON-schema structured output.
- Disables thinking so the judge returns only the requested visible judgment.
- Uses the locked seed = 42.
- Records exact transmitted prompt, prompt hash, context hashes, raw response,
  timing, token counts, Ollama version, and model metadata when available.
- Does not calculate scientific metrics.
- Does not load or send gold labels.
- Does not modify any existing artifacts.

Run from:
    D:\\rag-llm-judge-reliability

Command:
    python scripts\\17_qwen_smoke_test.py
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NoReturn
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd

PROJECT_ROOT = Path(r"D:\rag-llm-judge-reliability")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.prompts.baseline_judge import (  # noqa: E402
    FactualityJudgment,
    PROMPT_VERSION,
    RESPONSE_SCHEMA,
    SYSTEM_INSTRUCTION,
    format_user_input,
)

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

SMOKE_DIR = PROJECT_ROOT / "experiments" / "runs" / "baseline" / "smoke"
OUTPUT_JSONL = SMOKE_DIR / "local_qwen3_8b_smoke.jsonl"
MANIFEST_PATH = SMOKE_DIR / "local_qwen3_8b_smoke_manifest.json"

OLLAMA_HOST = "http://127.0.0.1:11434"
MODEL = "qwen3:8b"
SEED = 42
OUTER_FOLD = 0
EXPECTED_LANGUAGES = ("DE", "EN", "ES", "FR", "HI")

MAX_ATTEMPTS = 3
BACKOFF_SECONDS = 2.0
TIMEOUT_SECONDS = 120.0

# Small visible output is sufficient because the locked baseline prompt asks
# for a concise rationale. This is an Ollama output-token ceiling only.
NUM_PREDICT = 512


def fail(message: str) -> NoReturn:
    raise RuntimeError(message)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def http_json(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    body = None
    headers = {}

    if payload is not None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"

    request = Request(
        url=url,
        data=body,
        headers=headers,
        method=method,
    )

    try:
        with urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            raw = response.read().decode("utf-8")
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Ollama HTTP {exc.code} from {url}: {detail}"
        ) from exc
    except URLError as exc:
        raise RuntimeError(
            f"Cannot reach Ollama at {OLLAMA_HOST}: {exc.reason}"
        ) from exc

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Ollama returned invalid JSON from {url}: {exc}"
        ) from exc

    if not isinstance(parsed, dict):
        raise RuntimeError(
            f"Ollama returned non-object JSON from {url}"
        )

    return parsed


def get_ollama_metadata() -> dict[str, Any]:
    version = http_json("GET", f"{OLLAMA_HOST}/api/version")
    show = http_json(
        "POST",
        f"{OLLAMA_HOST}/api/show",
        {"model": MODEL},
    )
    tags = http_json("GET", f"{OLLAMA_HOST}/api/tags")

    installed_names: list[str] = []
    for item in tags.get("models", []):
        if isinstance(item, dict) and isinstance(item.get("name"), str):
            installed_names.append(item["name"])

    if MODEL not in installed_names:
        fail(
            f"Required model {MODEL!r} is not present in Ollama tags. "
            f"Installed names include: {installed_names}"
        )

    return {
        "ollama_version": version.get("version"),
        "model": MODEL,
        "model_show": show,
        "installed_model_names": installed_names,
    }


def load_smoke_rows() -> pd.DataFrame:
    if not CANONICAL_PATH.exists():
        fail(f"Missing canonical dataset: {CANONICAL_PATH}")
    if not ASSIGNMENTS_PATH.exists():
        fail(f"Missing split assignments: {ASSIGNMENTS_PATH}")

    # Explicitly request only non-gold columns. This prevents the smoke test
    # from loading gold-label columns at all.
    data_columns = [
        "language",
        "query_id",
        "sentence_id",
        "query",
        "context_json",
        "sentence",
    ]
    df = pd.read_parquet(
        CANONICAL_PATH,
        columns=data_columns,
        engine="pyarrow",
    )

    assignments = pd.read_parquet(
        ASSIGNMENTS_PATH,
        columns=["language", "query_id", "outer_fold"],
        engine="pyarrow",
    )

    df["language"] = df["language"].astype(str).str.upper()
    df["query_id"] = df["query_id"].astype(str)
    df["sentence_id"] = df["sentence_id"].astype(int)

    assignments["language"] = (
        assignments["language"].astype(str).str.upper()
    )
    assignments["query_id"] = assignments["query_id"].astype(str)
    assignments["outer_fold"] = assignments["outer_fold"].astype(int)

    assignments["query_key"] = (
        assignments["language"] + "::" + assignments["query_id"]
    )

    if assignments["query_key"].duplicated().any():
        fail("Split assignments contain duplicate query keys.")

    selected_keys = set(
        assignments.loc[
            assignments["outer_fold"] == OUTER_FOLD,
            "query_key",
        ].tolist()
    )

    df["query_key"] = (
        df["language"] + "::" + df["query_id"]
    )

    fold_df = df[df["query_key"].isin(selected_keys)].copy()

    if fold_df.empty:
        fail(f"Outer fold {OUTER_FOLD} contains no rows.")

    chosen: list[pd.Series] = []

    for language in EXPECTED_LANGUAGES:
        candidates = (
            fold_df[fold_df["language"] == language]
            .sort_values(
                ["query_id", "sentence_id"],
                kind="mergesort",
            )
        )

        if candidates.empty:
            fail(
                f"No outer-fold {OUTER_FOLD} example found for language "
                f"{language}."
            )

        chosen.append(candidates.iloc[0])

    result = pd.DataFrame(chosen).reset_index(drop=True)

    if len(result) != len(EXPECTED_LANGUAGES):
        fail("Smoke selection did not produce exactly 5 rows.")

    return result


def parse_context(context_json: str, query_id: str) -> list[str]:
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
                f"Unexpected context schema for {query_id!r}, "
                f"entry {index}"
            )

        text = entry["text"]
        if not isinstance(text, str) or not text.strip():
            fail(
                f"Invalid context text for {query_id!r}, entry {index}"
            )

        texts.append(text)

    return texts


def call_qwen(
    exact_input: str,
) -> tuple[
    dict[str, str],
    dict[str, Any],
    dict[str, Any],
]:
    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_INSTRUCTION,
            },
            {
                "role": "user",
                "content": exact_input,
            },
        ],
        "stream": False,
        "think": False,
        "format": RESPONSE_SCHEMA,
        "options": {
            "seed": SEED,
            "num_predict": NUM_PREDICT,
        },
    }

    errors: list[dict[str, Any]] = []

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            started = time.perf_counter()
            response = http_json(
                "POST",
                f"{OLLAMA_HOST}/api/chat",
                payload,
            )
            latency = time.perf_counter() - started

            if response.get("done") is not True:
                fail(
                    f"Ollama response did not finish: "
                    f"done={response.get('done')!r}"
                )

            done_reason = response.get("done_reason")
            if done_reason not in (None, "stop"):
                fail(
                    f"Ollama generation ended with unexpected "
                    f"done_reason={done_reason!r}"
                )

            message = response.get("message")
            if not isinstance(message, dict):
                fail("Ollama response missing message object.")

            content = message.get("content")
            if not isinstance(content, str) or not content.strip():
                fail("Ollama returned empty assistant content.")

            try:
                parsed = json.loads(content)
            except json.JSONDecodeError as exc:
                fail(f"Ollama returned invalid structured JSON: {exc}")

            validated = FactualityJudgment.model_validate(parsed)

            usage = {
                key: response.get(key)
                for key in (
                    "prompt_eval_count",
                    "prompt_eval_duration",
                    "eval_count",
                    "eval_duration",
                    "total_duration",
                    "load_duration",
                )
                if response.get(key) is not None
            }

            return (
                {
                    "verdict": validated.verdict,
                    "rationale": validated.rationale.strip(),
                },
                {
                    "latency_seconds": latency,
                    "attempt": attempt,
                    "done_reason": done_reason,
                    "usage": usage,
                },
                response,
            )

        except Exception as exc:
            errors.append(
                {
                    "attempt": attempt,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )

            if attempt == MAX_ATTEMPTS:
                raise RuntimeError(
                    "Qwen request failed after "
                    f"{MAX_ATTEMPTS} attempts: {errors[-1]['error']}"
                ) from exc

            time.sleep(BACKOFF_SECONDS * (2 ** (attempt - 1)))

    raise RuntimeError("Unreachable retry state.")


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(record, ensure_ascii=False) + "\n"
        )
        handle.flush()


def raw_model_response(response: dict[str, Any]) -> dict[str, Any]:
    # Preserve the provider response exactly as JSON where possible.
    return response


def main() -> int:
    try:
        SMOKE_DIR.mkdir(parents=True, exist_ok=True)

        metadata = get_ollama_metadata()
        rows = load_smoke_rows()

        # Refuse to append to an existing smoke artifact. A smoke test must
        # represent one clean, explicit execution.
        if OUTPUT_JSONL.exists() or MANIFEST_PATH.exists():
            fail(
                "Smoke artifacts already exist. Rename/archive the previous "
                "Qwen smoke artifacts before starting a new smoke run."
            )

        run_started = datetime.now(timezone.utc).isoformat()

        print("=" * 70)
        print("QWEN3-8B LOCAL SMOKE TEST")
        print("=" * 70)
        print(f"Judge       : local_qwen3_8b")
        print(f"Provider    : local_ollama")
        print(f"Model       : {MODEL}")
        print(f"Ollama      : {metadata.get('ollama_version')}")
        print(f"Outer fold  : {OUTER_FOLD}")
        print(f"Smoke rows  : {len(rows)}")
        print(f"Prompt version: {PROMPT_VERSION}")
        print("Gold labels loaded/sent: NO")
        print("Tools/web/retrieval      : DISABLED")
        print()

        successful = 0
        failures: list[dict[str, Any]] = []

        for index, (_, row) in enumerate(rows.iterrows(), start=1):
            language = str(row["language"]).upper()
            query_id = str(row["query_id"])
            sentence_id = int(row["sentence_id"])

            context_texts = parse_context(
                str(row["context_json"]),
                query_id,
            )

            exact_prompt = format_user_input(
                question=str(row["query"]),
                context_texts=context_texts,
                candidate_sentence=str(row["sentence"]),
            )

            full_request_text = (
                SYSTEM_INSTRUCTION + "\n\n" + exact_prompt
            )

            prompt_hash = sha256_text(full_request_text)
            context_hashes = [
                sha256_text(text)
                for text in context_texts
            ]

            try:
                decision, run_metadata, raw_response = call_qwen(
                    exact_input=exact_prompt,
                )

                record = {
                    "record_type": "baseline_smoke_judgment",
                    "timestamp_utc": datetime.now(
                        timezone.utc
                    ).isoformat(),
                    "run_started_utc": run_started,
                    "judge_id": "local_qwen3_8b",
                    "provider": "local_ollama",
                    "model": MODEL,
                    "ollama_version": metadata.get("ollama_version"),
                    "prompt_version": PROMPT_VERSION,
                    "seed": SEED,
                    "outer_fold": OUTER_FOLD,
                    "language": language,
                    "query_id": query_id,
                    "sentence_id": sentence_id,
                    "verdict": decision["verdict"],
                    "rationale": decision["rationale"],
                    "request_latency_seconds": run_metadata[
                        "latency_seconds"
                    ],
                    "attempts_used": run_metadata["attempt"],
                    "done_reason": run_metadata["done_reason"],
                    "usage": run_metadata["usage"],
                    "expected_api_cost_usd": 0.0,
                    "tools_enabled": False,
                    "web_search_enabled": False,
                    "external_retrieval_enabled": False,
                    "input": {
                        "question": str(row["query"]),
                        "context_texts": context_texts,
                        "candidate_sentence": str(row["sentence"]),
                        "exact_prompt": exact_prompt,
                        "full_request_text_sha256": prompt_hash,
                        "context_text_sha256": context_hashes,
                    },
                    "raw_response": raw_model_response(
                        raw_response
                    ),
                }

                append_jsonl(OUTPUT_JSONL, record)
                successful += 1

                print(
                    f"[{index}/5] {language} "
                    f"q={query_id} s={sentence_id} "
                    f"→ {decision['verdict']}"
                )

            except Exception as exc:
                failure = {
                    "record_type": "baseline_smoke_failure",
                    "timestamp_utc": datetime.now(
                        timezone.utc
                    ).isoformat(),
                    "run_started_utc": run_started,
                    "judge_id": "local_qwen3_8b",
                    "provider": "local_ollama",
                    "model": MODEL,
                    "ollama_version": metadata.get("ollama_version"),
                    "prompt_version": PROMPT_VERSION,
                    "seed": SEED,
                    "outer_fold": OUTER_FOLD,
                    "language": language,
                    "query_id": query_id,
                    "sentence_id": sentence_id,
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
                        "exact_prompt": exact_prompt,
                        "full_request_text_sha256": prompt_hash,
                        "context_text_sha256": context_hashes,
                    },
                }

                append_jsonl(OUTPUT_JSONL, failure)
                failures.append(failure)

                print(
                    f"[FAIL] {language} q={query_id} "
                    f"s={sentence_id}: {type(exc).__name__}: {exc}"
                )

        status = (
            "PASS"
            if successful == len(rows) and not failures
            else "PARTIAL_FAILURE"
        )

        manifest = {
            "experiment_id": "EXP1_1C_QWEN_LOCAL_SMOKE",
            "status": status,
            "judge_id": "local_qwen3_8b",
            "provider": "local_ollama",
            "model": MODEL,
            "ollama_host": OLLAMA_HOST,
            "ollama_version": metadata.get("ollama_version"),
            "prompt_version": PROMPT_VERSION,
            "seed": SEED,
            "outer_fold": OUTER_FOLD,
            "num_predict": NUM_PREDICT,
            "expected_rows": len(rows),
            "successful_records": successful,
            "failed_records": len(failures),
            "gold_labels_loaded_by_runner": False,
            "gold_labels_sent_to_provider": False,
            "tools_enabled": False,
            "web_search_enabled": False,
            "external_retrieval_enabled": False,
            "expected_api_cost_usd": 0.0,
            "output_jsonl": str(OUTPUT_JSONL),
            "note": (
                "Smoke-test artifact only. No scientific metrics are "
                "computed from this run."
            ),
        }

        MANIFEST_PATH.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2)
            + "\n",
            encoding="utf-8",
        )

        print()
        print("=" * 70)
        print("QWEN3-8B LOCAL SMOKE TEST COMPLETE")
        print("=" * 70)
        print(f"Successful records : {successful}")
        print(f"Failed records     : {len(failures)}")
        print(f"JSONL              : {OUTPUT_JSONL}")
        print(f"Manifest           : {MANIFEST_PATH}")
        print(f"Status             : {status}")
        print("=" * 70)

        return 0 if status == "PASS" else 1

    except Exception as exc:
        print()
        print("=" * 70)
        print("QWEN3-8B LOCAL SMOKE TEST FAILED")
        print("=" * 70)
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
