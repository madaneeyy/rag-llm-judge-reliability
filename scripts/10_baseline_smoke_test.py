"""
Experiment 1.1 — Baseline judge smoke test.

This is an infrastructure test, not a scientific evaluation.

It makes five calls to each hosted primary judge:
    - Groq GPT-OSS 120B
    - Gemini 3.8 Flash

It validates:
    - frozen canonical input loading;
    - provider API compatibility;
    - structured JSON output;
    - schema validation;
    - usage metadata;
    - latency;
    - retry handling;
    - raw provider response preservation.

No gold labels are sent to the model and no accuracy metric is computed.

Run from:
    D:\rag-llm-judge-reliability

Command:
    python scripts\10_baseline_smoke_test.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NoReturn

# When launched as `python scripts\10_baseline_smoke_test.py`, Python may put
# the scripts directory first on sys.path. Add the fixed project root so the
# local `src` package is importable without requiring PYTHONPATH.
PROJECT_ROOT = Path(r"D:\rag-llm-judge-reliability")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from dotenv import load_dotenv

from src.prompts.baseline_judge import (
    FactualityJudgment,
    PROMPT_VERSION,
    RESPONSE_SCHEMA,
    SYSTEM_INSTRUCTION,
    format_user_input,
)


CANONICAL_PATH = (
    PROJECT_ROOT / "data" / "processed" / "memerag_ext_canonical.parquet"
)

SMOKE_DIR = PROJECT_ROOT / "experiments" / "runs" / "baseline" / "smoke"

GROQ_MODEL = "openai/gpt-oss-120b"
GEMINI_MODEL = "gemini-3.5-flash-lite"

SEED = 42
MAX_COMPLETION_TOKENS = 1024
MAX_OUTPUT_TOKENS = 1024
MAX_ATTEMPTS = 3
BACKOFF_SECONDS = 2
TIMEOUT_SECONDS = 120


def fail(message: str) -> NoReturn:
    raise RuntimeError(message)


def ensure_project_root() -> None:
    if not PROJECT_ROOT.exists():
        fail(f"Project root does not exist: {PROJECT_ROOT}")

    if Path.cwd().resolve() != PROJECT_ROOT.resolve():
        fail(
            "Run from the project root:\n"
            f"Expected: {PROJECT_ROOT}\n"
            f"Observed: {Path.cwd().resolve()}"
        )


def load_canonical() -> pd.DataFrame:
    if not CANONICAL_PATH.exists():
        fail(f"Missing canonical dataset: {CANONICAL_PATH}")

    df = pd.read_parquet(CANONICAL_PATH, engine="pyarrow")

    required = {
        "language",
        "query_id",
        "sentence_id",
        "query",
        "context_json",
        "sentence",
    }

    missing = sorted(required - set(df.columns))
    if missing:
        fail(f"Canonical dataset missing columns: {missing}")

    examples: list[pd.Series] = []

    for language in ["DE", "EN", "ES", "FR", "HI"]:
        subset = df[
            df["language"].astype(str).str.upper() == language
        ].sort_values(
            ["query_id", "sentence_id"],
            kind="mergesort",
        )

        if subset.empty:
            fail(f"No canonical rows found for language {language}")

        examples.append(subset.iloc[0])

    result = pd.DataFrame(examples).reset_index(drop=True)

    if len(result) != 5:
        fail(f"Expected five smoke examples, observed {len(result)}")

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
                f"Unexpected context schema for {query_id!r}, entry {index}"
            )

        text = entry["text"]
        if not isinstance(text, str) or not text.strip():
            fail(
                f"Invalid context text for {query_id!r}, entry {index}"
            )

        texts.append(text)

    return texts


def validate_decision(data: Any) -> dict[str, str]:
    try:
        validated = FactualityJudgment.model_validate(data)
    except Exception as exc:
        fail(f"Structured response failed schema validation: {exc}")

    return {
        "verdict": validated.verdict,
        "rationale": validated.rationale.strip(),
    }


def extract_groq_usage(response: Any) -> dict[str, Any]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return {}

    result: dict[str, Any] = {}

    for name in [
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "prompt_time",
        "completion_time",
        "queue_time",
        "total_time",
        "reasoning_tokens",
    ]:
        value = getattr(usage, name, None)
        if value is not None:
            result[name] = value

    return result


def extract_gemini_usage(response: Any) -> dict[str, Any]:
    usage = getattr(response, "usage", None)
    if usage is None:
        usage = getattr(response, "usage_metadata", None)

    if usage is None:
        return {}

    if isinstance(usage, dict):
        return {
            str(key): value
            for key, value in usage.items()
            if value is not None
        }

    result: dict[str, Any] = {}

    for name in [
        "prompt_token_count",
        "candidates_token_count",
        "total_token_count",
        "thoughts_token_count",
        "cached_content_token_count",
        "total_tokens",
        "input_tokens",
        "output_tokens",
    ]:
        value = getattr(usage, name, None)
        if value is not None:
            result[name] = value

    return result


def jsonable_response(response: Any) -> Any:
    for method_name in ("model_dump", "to_json_dict"):
        method = getattr(response, method_name, None)

        if not callable(method):
            continue

        try:
            if method_name == "model_dump":
                value = method(mode="json")
            else:
                value = method()

            json.dumps(value, ensure_ascii=False)
            return value

        except Exception:
            continue

    return {"_raw_response_repr": repr(response)}


def call_groq(
    user_text: str,
) -> tuple[dict[str, str], dict[str, Any], Any]:
    try:
        from groq import Groq
    except ImportError as exc:
        raise RuntimeError("Install Groq SDK with: pip install groq") from exc

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        fail("GROQ_API_KEY is not configured")

    client = Groq(
        api_key=api_key,
        timeout=TIMEOUT_SECONDS,
    )

    last_error: Exception | None = None

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            started = time.perf_counter()

            response = client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": SYSTEM_INSTRUCTION + "\n\n" + user_text,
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

            choices = getattr(response, "choices", None)
            if not choices:
                fail("Groq returned no choices")

            message = choices[0].message
            content = getattr(message, "content", None)

            if not isinstance(content, str) or not content.strip():
                fail("Groq returned empty message content")

            parsed = json.loads(content)
            decision = validate_decision(parsed)

            return (
                decision,
                {
                    "latency_seconds": latency,
                    "attempt": attempt,
                    "usage": extract_groq_usage(response),
                },
                response,
            )

        except Exception as exc:
            last_error = exc

            if attempt >= MAX_ATTEMPTS:
                break

            time.sleep(BACKOFF_SECONDS * (2 ** (attempt - 1)))

    assert last_error is not None
    raise RuntimeError(
        f"Groq smoke call failed after {MAX_ATTEMPTS} attempts: "
        f"{type(last_error).__name__}: {last_error}"
    )


def call_gemini(
    user_text: str,
) -> tuple[dict[str, str], dict[str, Any], Any]:
    try:
        from google import genai
    except ImportError as exc:
        raise RuntimeError(
            "Google GenAI SDK is required. Install with: pip install google-genai"
        ) from exc

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        fail("GEMINI_API_KEY is not configured")

    client = genai.Client(api_key=api_key)

    # Provider-specific schema follows the exact schema shape that passed the
    # one-call Gemini 3.5 Flash-Lite compatibility probe.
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

    last_error: Exception | None = None

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            started = time.perf_counter()

            interaction = client.interactions.create(
                model=GEMINI_MODEL,
                input=SYSTEM_INSTRUCTION + "\n\n" + user_text,
                response_format=response_format,
                generation_config={
                    "thinking_level": "medium",
                    "max_output_tokens": MAX_OUTPUT_TOKENS,
                    "seed": SEED,
                },
                store=False,
            )

            latency = time.perf_counter() - started

            content = getattr(interaction, "output_text", None)
            if not isinstance(content, str) or not content.strip():
                fail("Gemini Interaction returned empty output_text")

            parsed = json.loads(content)
            decision = validate_decision(parsed)

            return (
                decision,
                {
                    "latency_seconds": latency,
                    "attempt": attempt,
                    "usage": extract_gemini_usage(interaction),
                },
                interaction,
            )

        except Exception as exc:
            last_error = exc

            if attempt >= MAX_ATTEMPTS:
                break

            time.sleep(BACKOFF_SECONDS * (2 ** (attempt - 1)))

    assert last_error is not None
    raise RuntimeError(
        f"Gemini smoke call failed after {MAX_ATTEMPTS} attempts: "
        f"{type(last_error).__name__}: {last_error}"
    )


def run_judge(
    provider: str,
    user_text: str,
) -> tuple[dict[str, str], dict[str, Any], Any]:
    if provider == "groq":
        return call_groq(user_text)

    if provider == "google_gemini":
        return call_gemini(user_text)

    fail(f"Unsupported provider: {provider!r}")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    try:
        ensure_project_root()
        load_dotenv(PROJECT_ROOT / ".env")

        # Validate dependencies before making any API call.
        try:
            from pydantic import BaseModel  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "Pydantic is required. Install with: pip install pydantic"
            ) from exc

        try:
            import groq  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "Groq SDK is required. Install with: pip install groq"
            ) from exc

        try:
            from google import genai  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "Google GenAI SDK is required. "
                "Install with: pip install google-genai"
            ) from exc

        df = load_canonical()

        examples: list[dict[str, Any]] = []

        for _, row in df.iterrows():
            context_texts = parse_context(
                str(row["context_json"]),
                str(row["query_id"]),
            )

            user_text = format_user_input(
                question=str(row["query"]),
                context_texts=context_texts,
                candidate_sentence=str(row["sentence"]),
            )

            examples.append(
                {
                    "language": str(row["language"]),
                    "query_id": str(row["query_id"]),
                    "sentence_id": int(row["sentence_id"]),
                    "query": str(row["query"]),
                    "context_texts": context_texts,
                    "candidate_sentence": str(row["sentence"]),
                    "user_prompt": user_text,
                }
            )

        SMOKE_DIR.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now(timezone.utc).strftime(
            "%Y%m%dT%H%M%SZ"
        )

        all_results: list[dict[str, Any]] = []

        providers = [
            (
                "groq_gpt_oss_120b",
                "groq",
                GROQ_MODEL,
            ),
            (
                "gemini_3_8_flash",
                "google_gemini",
                GEMINI_MODEL,
            ),
        ]

        print("=" * 70)
        print("BASELINE JUDGE SMOKE TEST")
        print("=" * 70)
        print(f"Examples per hosted judge: {len(examples)}")
        print("Gold labels sent to model: NO")
        print("Tools/web/retrieval: DISABLED")
        print()

        for judge_id, provider, model in providers:
            for example in examples:
                try:
                    decision, metadata, raw_response = run_judge(
                        provider=provider,
                        user_text=example["user_prompt"],
                    )

                    all_results.append(
                        {
                            "record_type": "smoke_judgment",
                            "timestamp_utc": datetime.now(
                                timezone.utc
                            ).isoformat(),
                            "judge_id": judge_id,
                            "provider": provider,
                            "model": model,
                            "prompt_version": PROMPT_VERSION,
                            "language": example["language"],
                            "query_id": example["query_id"],
                            "sentence_id": example["sentence_id"],
                            "verdict": decision["verdict"],
                            "rationale": decision["rationale"],
                            "latency_seconds": metadata[
                                "latency_seconds"
                            ],
                            "attempt": metadata["attempt"],
                            "usage": metadata["usage"],
                            "expected_api_cost_usd": 0.0,
                            "tools_enabled": False,
                            "web_search_enabled": False,
                            "external_retrieval_enabled": False,
                            "raw_response": jsonable_response(raw_response),
                        }
                    )

                    print(
                        f"{judge_id:24s} "
                        f"{example['language']} "
                        f"q={example['query_id']} "
                        f"s={example['sentence_id']} "
                        f"→ {decision['verdict']}"
                    )

                except Exception as exc:
                    all_results.append(
                        {
                            "record_type": "smoke_failure",
                            "timestamp_utc": datetime.now(
                                timezone.utc
                            ).isoformat(),
                            "judge_id": judge_id,
                            "provider": provider,
                            "model": model,
                            "prompt_version": PROMPT_VERSION,
                            "language": example["language"],
                            "query_id": example["query_id"],
                            "sentence_id": example["sentence_id"],
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                            "expected_api_cost_usd": 0.0,
                            "tools_enabled": False,
                            "web_search_enabled": False,
                            "external_retrieval_enabled": False,
                        }
                    )

                    print(
                        f"{judge_id:24s} "
                        f"{example['language']} "
                        f"q={example['query_id']} "
                        f"s={example['sentence_id']} "
                        f"→ FAILED: {type(exc).__name__}: {exc}"
                    )

        output_path = SMOKE_DIR / f"smoke_{timestamp}.jsonl"
        manifest_path = SMOKE_DIR / f"smoke_{timestamp}_manifest.json"

        write_jsonl(output_path, all_results)

        successful = sum(
            row.get("record_type") == "smoke_judgment"
            for row in all_results
        )
        failures = sum(
            row.get("record_type") == "smoke_failure"
            for row in all_results
        )

        manifest = {
            "experiment_id": "EXP1_1_BASELINE_SMOKE",
            "status": "PASS" if failures == 0 else "FAIL",
            "timestamp_utc": timestamp,
            "prompt_version": PROMPT_VERSION,
            "judges": [
                {
                    "judge_id": judge_id,
                    "provider": provider,
                    "model": model,
                }
                for judge_id, provider, model in providers
            ],
            "examples_per_judge": len(examples),
            "total_attempted": len(all_results),
            "successful": successful,
            "failures": failures,
            "expected_api_cost_usd": 0.0,
            "note": (
                "Infrastructure smoke test only. No scientific performance "
                "claim or model-selection decision should be based on it."
            ),
            "gemini_api": "Interactions API",
            "gemini_model": GEMINI_MODEL,
        }

        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        print()
        print("=" * 70)
        print("BASELINE JUDGE SMOKE TEST COMPLETE")
        print("=" * 70)
        print(f"Successful calls: {successful}")
        print(f"Failed calls    : {failures}")
        print(f"JSONL           : {output_path}")
        print(f"Manifest        : {manifest_path}")

        if failures:
            print("Smoke test status: FAIL")
            return 1

        print("Smoke test status: PASS")
        print("No scientific performance claim was computed.")
        return 0

    except Exception as exc:
        print()
        print("=" * 70)
        print("BASELINE JUDGE SMOKE TEST FAILED")
        print("=" * 70)
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
