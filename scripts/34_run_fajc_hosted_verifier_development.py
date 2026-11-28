"""FAJC-RAG hosted verifier development runner.

Execution v4: Gemini Interactions run in background and are polled by ID.
Existing development prompts/model/data settings and successful checkpoints are preserved.

Providers:
  groq_gpt_oss_120b
  gemini_3_5_flash_lite

Modes:
  --smoke: one ANI + one CON example per outer fold (5 each)
  full:    all 640 ANI and/or all 132 CON development rows

Development only. Calibration and outer-test rows are never sent to providers.
Gold/router labels are used only for local row selection and are never sent.
"""

from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NoReturn

import pandas as pd
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
DEVELOPMENT_PATH = PROJECT_ROOT / "experiments" / "runs" / "fajc_rag" / "development" / "fajc_development_calibration.parquet"
FAJC_RUNNER_PATH = PROJECT_ROOT / "scripts" / "33_run_fajc_verifier_development.py"
OUTPUT_ROOT = PROJECT_ROOT / "experiments" / "runs" / "fajc_rag" / "verifier_development" / "hosted"
EXPECTED_SHA = "a9269f7d7071dd3ee3b3d7e919d29d7ff8df6e18f8db435629ce8c64f9714511"
EXPECTED_ARTIFACT_ROWS = 5408
EXPECTED_DEVELOPMENT_ROWS = 3566
EXPECTED_COUNTS = {"ANI": 640, "CON": 132}

JUDGES = {
    "groq_gpt_oss_120b": {"provider": "groq", "model": "openai/gpt-oss-120b"},
    "gemini_3_5_flash_lite": {"provider": "google_gemini", "model": "gemini-3.5-flash-lite"},
}

SEED = 42
MAX_ATTEMPTS = 3
BACKOFF_SECONDS = 2.0
TIMEOUT_SECONDS = 120.0
MIN_REQUEST_INTERVAL_SECONDS = 2.1

GROQ_REASONING_EFFORT = "medium"
GROQ_INCLUDE_REASONING = False
GROQ_MAX_COMPLETION_TOKENS = 1024
GEMINI_THINKING_LEVEL = "medium"
GEMINI_MAX_OUTPUT_TOKENS = 4096
GEMINI_POLL_INTERVAL_SECONDS = 5.0
GEMINI_MAX_BACKGROUND_WAIT_SECONDS = 900.0
GEMINI_MAX_CONSECUTIVE_POLL_ERRORS = 3
GEMINI_INTERACTIONS_API_ROOT = "https://generativelanguage.googleapis.com/v1beta/interactions"
GEMINI_API_REVISION = "2026-05-20"


def fail(message: str) -> NoReturn:
    raise RuntimeError(message)


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def load_completed(path: Path, judge_id: str, verifier: str) -> set[tuple[int, str, str, int]]:
    if not path.exists():
        return set()
    out = set()
    with path.open("r", encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("record_type") != "fajc_verifier_judgment" or rec.get("status") != "success":
                continue
            if rec.get("judge_id") != judge_id or rec.get("verifier") != verifier:
                continue
            try:
                out.add((int(rec["outer_evaluation_fold"]), str(rec["language"]).upper(), str(rec["query_id"]), int(rec["sentence_id"])))
            except Exception as exc:
                fail(f"Malformed checkpoint key at line {n}: {exc}")
    return out


def raw_to_jsonable(obj: Any) -> Any:
    if isinstance(obj, (dict, list, str, int, float, bool)) or obj is None:
        return obj
    for name in ("model_dump", "to_json_dict"):
        fn = getattr(obj, name, None)
        if callable(fn):
            try:
                value = fn(mode="json") if name == "model_dump" else fn()
                json.dumps(value, ensure_ascii=False)
                return value
            except Exception:
                pass
    return {"_raw_response_repr": repr(obj)}


def validate_decision(parsed: Any) -> dict[str, str]:
    if not isinstance(parsed, dict):
        fail("Structured response is not a JSON object.")
    if set(parsed) != {"verdict", "rationale"}:
        fail(f"Structured response fields are {sorted(parsed)}; expected ['rationale', 'verdict'].")
    if parsed["verdict"] not in {"Supported", "Not Supported"}:
        fail(f"Invalid verdict: {parsed['verdict']!r}")
    if not isinstance(parsed["rationale"], str) or not parsed["rationale"].strip():
        fail("Rationale must be a non-empty string.")
    return {"verdict": parsed["verdict"], "rationale": parsed["rationale"].strip()}


def load_fajc_runner():
    if not FAJC_RUNNER_PATH.exists():
        fail(f"Missing validated FAJC v2 runner: {FAJC_RUNNER_PATH}")
    spec = importlib.util.spec_from_file_location("fajc_v2", FAJC_RUNNER_PATH)
    if spec is None or spec.loader is None:
        fail("Could not load validated FAJC v2 runner.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if module.ANI_PROMPT_VERSION != "fajc-ani-v2-development":
        fail(f"Unexpected ANI prompt version: {module.ANI_PROMPT_VERSION}")
    if module.CON_PROMPT_VERSION != "fajc-con-v0-development":
        fail(f"Unexpected CON prompt version: {module.CON_PROMPT_VERSION}")
    return module


FAJC = load_fajc_runner()
ANI_PROMPT_VERSION = FAJC.ANI_PROMPT_VERSION
CON_PROMPT_VERSION = FAJC.CON_PROMPT_VERSION
ANI_INSTRUCTION = FAJC.ANI_INSTRUCTION
CON_INSTRUCTION = FAJC.CON_INSTRUCTION
RESPONSE_SCHEMA = FAJC.RESPONSE_SCHEMA


def load_development() -> pd.DataFrame:
    if not DEVELOPMENT_PATH.exists():
        fail(f"Missing development artifact: {DEVELOPMENT_PATH}")
    observed = sha256_file(DEVELOPMENT_PATH)
    if observed != EXPECTED_SHA:
        fail(f"Development SHA mismatch. Expected {EXPECTED_SHA}; observed {observed}")
    df = pd.read_parquet(DEVELOPMENT_PATH)
    if len(df) != EXPECTED_ARTIFACT_ROWS:
        fail(f"Expected {EXPECTED_ARTIFACT_ROWS} artifact rows; observed {len(df)}")
    required = {"outer_evaluation_fold", "fajc_partition", "language", "query_id", "sentence_id", "query", "context_json", "sentence", "router_target"}
    missing = required - set(df.columns)
    if missing:
        fail(f"Missing development columns: {sorted(missing)}")
    dev = df[df["fajc_partition"].astype(str) == "development"].copy()
    if len(dev) != EXPECTED_DEVELOPMENT_ROWS:
        fail(f"Expected {EXPECTED_DEVELOPMENT_ROWS} development rows; observed {len(dev)}")
    counts = dev["router_target"].astype(str).value_counts().to_dict()
    for target, expected in EXPECTED_COUNTS.items():
        if counts.get(target, 0) != expected:
            fail(f"Unexpected {target} development count: {counts.get(target, 0)}")
    return dev


def select_rows(dev: pd.DataFrame, verifier: str, smoke: bool) -> pd.DataFrame:
    target = "ANI" if verifier == "ani" else "CON"
    rows = dev[dev["router_target"].astype(str) == target].copy()
    if not smoke:
        expected = EXPECTED_COUNTS[target]
        if len(rows) != expected:
            fail(f"Expected {expected} {target} rows; observed {len(rows)}")
        return rows.sort_values(["outer_evaluation_fold", "language", "query_id", "sentence_id"], key=lambda s: s.astype(str), kind="mergesort").reset_index(drop=True)

    selected = []
    for fold in sorted(dev["outer_evaluation_fold"].astype(int).unique()):
        cand = rows[rows["outer_evaluation_fold"].astype(int) == fold].sort_values(["language", "query_id", "sentence_id"], key=lambda s: s.astype(str), kind="mergesort").reset_index(drop=True)
        if cand.empty:
            fail(f"No {target} smoke example in fold {fold}")
        selected.append(cand.iloc[(fold * 17) % len(cand)])
    return pd.DataFrame(selected).reset_index(drop=True)


def build_provider_prompt(verifier: str, row: pd.Series) -> tuple[str, list[str]]:
    question = str(row["query"]).strip()
    sentence = str(row["sentence"]).strip()
    context = FAJC.parse_context(row["context_json"])
    instruction = ANI_INSTRUCTION if verifier == "ani" else CON_INSTRUCTION
    task = FAJC.format_user_input(question=question, context_texts=context, candidate_sentence=sentence)
    prompt = instruction + "\n\n" + task
    for forbidden in ["router_target", "gold_factuality", "gold_fine_grained_factuality", "fajc_partition", "outer_evaluation_fold"]:
        if forbidden in prompt:
            fail(f"Forbidden metadata in provider prompt: {forbidden}")
    return prompt, context


def rate_limited(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "429" in msg or "rate_limit" in msg or "rate limit" in msg or "too_many_requests" in msg


def call_groq(prompt: str):
    from groq import Groq
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        fail("GROQ_API_KEY is missing.")
    client = Groq(api_key=key, timeout=TIMEOUT_SECONDS)
    errors = []
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            started = time.perf_counter()
            response = client.chat.completions.create(
                model=JUDGES["groq_gpt_oss_120b"]["model"],
                messages=[{"role": "user", "content": prompt}],
                reasoning_effort=GROQ_REASONING_EFFORT,
                include_reasoning=GROQ_INCLUDE_REASONING,
                max_completion_tokens=GROQ_MAX_COMPLETION_TOKENS,
                seed=SEED,
                stream=False,
                response_format={"type": "json_schema", "json_schema": {"name": "rag_factuality_judgment", "strict": True, "schema": RESPONSE_SCHEMA}},
                tool_choice="none",
            )
            latency = time.perf_counter() - started
            if not response.choices:
                fail("Groq returned no choices.")
            content = response.choices[0].message.content
            parsed = validate_decision(json.loads(content))
            usage = getattr(response, "usage", None)
            usage_dict = {}
            for field in ["prompt_tokens", "completion_tokens", "total_tokens", "reasoning_tokens", "prompt_time", "completion_time", "queue_time", "total_time"]:
                value = getattr(usage, field, None) if usage is not None else None
                if value is not None:
                    usage_dict[field] = value
            return parsed, {"latency_seconds": latency, "attempt": attempt, "usage": usage_dict}, response, errors
        except Exception as exc:
            if rate_limited(exc) and ("tokens per day" in str(exc).lower() or "tpd" in str(exc).lower()):
                raise ProviderQuotaExhausted(str(exc)) from exc
            errors.append({"attempt": attempt, "error_type": type(exc).__name__, "error": str(exc)})
            if attempt < MAX_ATTEMPTS:
                time.sleep(BACKOFF_SECONDS * (2 ** (attempt - 1)))
    fail(f"Groq failed after {MAX_ATTEMPTS} attempts: {errors[-1]['error']}")


class ProviderQuotaExhausted(RuntimeError):
    pass


class BackgroundTerminalError(RuntimeError):
    """The server completed a background interaction without a usable result."""


class BackgroundPollingError(RuntimeError):
    """Polling failed repeatedly; pending interaction ID is kept for resume."""


class BackgroundPollingTimeout(TimeoutError):
    """Local polling budget elapsed; pending interaction ID is kept for resume."""


def _status_text(interaction: Any) -> str:
    if isinstance(interaction, dict):
        status = interaction.get("status")
    else:
        status = getattr(interaction, "status", None)
    value = getattr(status, "value", status)
    return str(value or "unknown").strip().lower()


def _rest_get_interaction(api_key: str, interaction_id: str) -> dict[str, Any]:
    """Retrieve one interaction using only x-goog-api-key authentication.

    The SDK polling path returned HTTP 400 saying multiple authentication
    credentials were received. Use the documented REST GET so this request
    carries exactly one credential and no Authorization header.
    """
    encoded_id = urllib.parse.quote(interaction_id, safe="")
    url = f"{GEMINI_INTERACTIONS_API_ROOT}/{encoded_id}"
    request = urllib.request.Request(
        url,
        headers={
            "x-goog-api-key": api_key,
            "Api-Revision": GEMINI_API_REVISION,
            "Accept": "application/json",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            raw = response.read().decode("utf-8", errors="replace")
            payload = json.loads(raw)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Gemini REST poll HTTP {exc.code}: {body or exc.reason}"
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Gemini REST poll network error: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Gemini REST poll returned invalid JSON: {exc}") from exc

    if not isinstance(payload, dict):
        raise RuntimeError(
            f"Gemini REST poll returned unexpected JSON type: {type(payload).__name__}"
        )
    return payload

def _row_key_dict(key: tuple[int, str, str, int]) -> dict[str, Any]:
    return {
        "outer_evaluation_fold": int(key[0]),
        "language": str(key[1]).upper(),
        "query_id": str(key[2]),
        "sentence_id": int(key[3]),
    }


def _row_key_from_pending(pending: dict[str, Any]) -> tuple[int, str, str, int]:
    try:
        key = pending["row_key"]
        return (
            int(key["outer_evaluation_fold"]),
            str(key["language"]).upper(),
            str(key["query_id"]),
            int(key["sentence_id"]),
        )
    except Exception as exc:
        fail(f"Malformed Gemini pending checkpoint: {exc}")


def load_pending_state(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        fail(f"Cannot read Gemini pending checkpoint {path}: {exc}")
    if not isinstance(value, dict) or not value.get("interaction_id"):
        fail(f"Gemini pending checkpoint is malformed: {path}")
    return value


def save_pending_state(path: Path, pending: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    payload = json.dumps(pending, ensure_ascii=False, indent=2) + "\n"
    with temp_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp_path, path)


def _is_daily_quota_error(exc: Exception) -> bool:
    message = str(exc).lower()
    daily_markers = (
        "requests per day",
        "request per day",
        "requests/day",
        "rpd",
        "per-day request quota",
        "daily request quota",
    )
    return rate_limited(exc) and any(marker in message for marker in daily_markers)


def _poll_gemini_background(
    api_key: str,
    interaction_id: str,
    *,
    poll_budget_seconds: float = GEMINI_MAX_BACKGROUND_WAIT_SECONDS,
) -> tuple[Any, float]:
    """Poll a persisted background interaction, never creating a duplicate."""
    poll_started = time.monotonic()
    last_status_report = 0.0
    consecutive_errors = 0

    while True:
        elapsed = time.monotonic() - poll_started
        if elapsed >= poll_budget_seconds:
            raise BackgroundPollingTimeout(
                f"Gemini background interaction {interaction_id} is still pending "
                f"after {elapsed:.1f}s. Its local pending checkpoint was retained; "
                "rerun the same command to resume polling this interaction."
            )

        try:
            interaction = _rest_get_interaction(api_key, interaction_id)
            consecutive_errors = 0
        except Exception as exc:
            if _is_daily_quota_error(exc):
                raise ProviderQuotaExhausted(str(exc)) from exc
            consecutive_errors += 1
            print(
                f"POLL WARNING id={interaction_id} "
                f"error={type(exc).__name__}: {exc} "
                f"({consecutive_errors}/{GEMINI_MAX_CONSECUTIVE_POLL_ERRORS})",
                flush=True,
            )
            if consecutive_errors >= GEMINI_MAX_CONSECUTIVE_POLL_ERRORS:
                raise BackgroundPollingError(
                    f"Could not poll background interaction {interaction_id} after "
                    f"{consecutive_errors} consecutive errors. Pending ID retained."
                ) from exc
            time.sleep(min(BACKOFF_SECONDS * (2 ** (consecutive_errors - 1)), 10.0))
            continue

        status = _status_text(interaction)
        elapsed = time.monotonic() - poll_started

        if status == "completed":
            return interaction, elapsed

        if status in {"failed", "cancelled", "canceled", "incomplete"}:
            if isinstance(interaction, dict):
                error_detail = interaction.get("error", interaction.get("errors"))
            else:
                error_detail = getattr(interaction, "error", None)
                if error_detail is None:
                    error_detail = getattr(interaction, "errors", None)
            raise BackgroundTerminalError(
                f"Gemini background interaction {interaction_id} reached "
                f"status={status}; provider detail={error_detail!r}"
            )

        if elapsed - last_status_report >= 30.0:
            print(
                f"BACKGROUND STATUS id={interaction_id} "
                f"status={status} elapsed={elapsed:.0f}s",
                flush=True,
            )
            last_status_report = elapsed

        time.sleep(GEMINI_POLL_INTERVAL_SECONDS)


def _parse_gemini_completed(interaction: Any) -> tuple[dict[str, str], dict[str, Any]]:
    status = _status_text(interaction)
    if status != "completed":
        raise BackgroundTerminalError(
            f"Expected completed Gemini interaction, got status={status}."
        )

    if isinstance(interaction, dict):
        content = interaction.get("output_text")
        usage = interaction.get("usage")
    else:
        content = getattr(interaction, "output_text", None)
        usage = getattr(interaction, "usage", None)
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Gemini completed interaction has empty output_text.")

    parsed = validate_decision(json.loads(content))
    usage_dict: dict[str, Any] = {}
    if isinstance(usage, dict):
        usage_dict = dict(usage)
    elif usage is not None:
        for field in [
            "input_tokens", "output_tokens", "total_tokens",
            "total_input_tokens", "total_output_tokens", "total_thought_tokens",
        ]:
            value = getattr(usage, field, None)
            if value is not None:
                usage_dict[field] = value
    return parsed, usage_dict


def call_gemini(
    prompt: str,
    *,
    pending_path: Path,
    row_key: tuple[int, str, str, int],
    prompt_hash: str,
    judge_id: str,
    verifier: str,
):
    """Submit Gemini work in background, persisting ID before polling.

    Background Interactions require storage so their IDs can be retrieved.
    If the process is interrupted, the pending checkpoint lets a later run poll
    the same interaction instead of launching a duplicate judgment.
    """
    from google import genai
    from google.genai import types

    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        fail("GEMINI_API_KEY is missing.")

    client = genai.Client(
        api_key=key,
        http_options=types.HttpOptions(
            timeout=int(TIMEOUT_SECONDS * 1000),
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )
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
                "rationale": {"type": "string"},
            },
            "required": ["verdict", "rationale"],
        },
    }
    errors: list[dict[str, Any]] = []
    prompt_version = ANI_PROMPT_VERSION if verifier == "ani" else CON_PROMPT_VERSION
    attempt_to_create = 1

    # If an earlier run was interrupted after dispatch, retrieve that same ID.
    existing = load_pending_state(pending_path)
    if existing is not None:
        checks = {
            "judge_id": existing.get("judge_id") == judge_id,
            "model": existing.get("model") == JUDGES[judge_id]["model"],
            "verifier": existing.get("verifier") == verifier,
            "prompt_version": existing.get("prompt_version") == prompt_version,
            "prompt_sha256": existing.get("prompt_sha256") == prompt_hash,
            "row_key": _row_key_from_pending(existing) == row_key,
        }
        failed = [name for name, okay in checks.items() if not okay]
        if failed:
            fail(
                "Existing Gemini pending checkpoint does not match the row/configuration: "
                f"{failed}. Do not delete it until its interaction ID is inspected."
            )

        interaction_id = str(existing["interaction_id"])
        existing_attempt = int(existing.get("create_attempt", 1))
        print(
            f"RESUMING BACKGROUND INTERACTION id={interaction_id} "
            f"create_attempt={existing_attempt}",
            flush=True,
        )
        try:
            final_interaction, poll_elapsed = _poll_gemini_background(
                key, interaction_id
            )
        except BackgroundTerminalError as exc:
            pending_path.unlink(missing_ok=True)
            errors.append({
                "attempt": existing_attempt,
                "error_type": type(exc).__name__,
                "error": str(exc),
            })
            attempt_to_create = existing_attempt + 1
        except (ProviderQuotaExhausted, BackgroundPollingError, BackgroundPollingTimeout):
            raise
        else:
            try:
                parsed, usage_dict = _parse_gemini_completed(final_interaction)
            except Exception as exc:
                pending_path.unlink(missing_ok=True)
                errors.append({
                    "attempt": existing_attempt,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                })
                attempt_to_create = existing_attempt + 1
            else:
                return parsed, {
                    "latency_seconds": poll_elapsed,
                    "attempt": existing_attempt,
                    "usage": usage_dict,
                }, final_interaction, errors

    for attempt in range(attempt_to_create, MAX_ATTEMPTS + 1):
        try:
            request_started = time.perf_counter()
            interaction = client.interactions.create(
                model=JUDGES["gemini_3_5_flash_lite"]["model"],
                input=prompt,
                response_format=response_format,
                generation_config={
                    "thinking_level": GEMINI_THINKING_LEVEL,
                    "max_output_tokens": GEMINI_MAX_OUTPUT_TOKENS,
                    "seed": SEED,
                },
                background=True,
                # Background execution needs server-side storage to poll by ID.
                # This differs from the former synchronous store=False requests.
                store=True,
                timeout=TIMEOUT_SECONDS,
            )
        except Exception as exc:
            if _is_daily_quota_error(exc):
                raise ProviderQuotaExhausted(str(exc)) from exc
            errors.append({
                "attempt": attempt,
                "error_type": type(exc).__name__,
                "error": str(exc),
            })
            if attempt < MAX_ATTEMPTS:
                time.sleep(BACKOFF_SECONDS * (2 ** (attempt - 1)))
                continue
            break

        interaction_id = getattr(interaction, "id", None)
        if not isinstance(interaction_id, str) or not interaction_id.strip():
            errors.append({
                "attempt": attempt,
                "error_type": "MissingInteractionId",
                "error": "Gemini background create response did not include an interaction ID.",
            })
            if attempt < MAX_ATTEMPTS:
                time.sleep(BACKOFF_SECONDS * (2 ** (attempt - 1)))
                continue
            break

        pending_state = {
            "pending_artifact_type": "fajc_gemini_background_interaction",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "interaction_id": interaction_id,
            "judge_id": judge_id,
            "provider": "google_gemini",
            "model": JUDGES[judge_id]["model"],
            "verifier": verifier,
            "prompt_version": prompt_version,
            "prompt_sha256": prompt_hash,
            "row_key": _row_key_dict(row_key),
            "create_attempt": attempt,
        }
        save_pending_state(pending_path, pending_state)
        print(
            f"BACKGROUND INTERACTION CREATED id={interaction_id} "
            f"create_attempt={attempt}; polling every "
            f"{GEMINI_POLL_INTERVAL_SECONDS:.0f}s",
            flush=True,
        )

        try:
            final_interaction, poll_elapsed = _poll_gemini_background(
                key, interaction_id
            )
        except BackgroundTerminalError as exc:
            pending_path.unlink(missing_ok=True)
            errors.append({
                "attempt": attempt,
                "error_type": type(exc).__name__,
                "error": str(exc),
            })
            if attempt < MAX_ATTEMPTS:
                time.sleep(BACKOFF_SECONDS * (2 ** (attempt - 1)))
                continue
            break
        except (ProviderQuotaExhausted, BackgroundPollingError, BackgroundPollingTimeout):
            # Keep the pending ID so a rerun can resume polling this interaction.
            raise

        try:
            parsed, usage_dict = _parse_gemini_completed(final_interaction)
        except Exception as exc:
            pending_path.unlink(missing_ok=True)
            errors.append({
                "attempt": attempt,
                "error_type": type(exc).__name__,
                "error": str(exc),
            })
            if attempt < MAX_ATTEMPTS:
                time.sleep(BACKOFF_SECONDS * (2 ** (attempt - 1)))
                continue
            break

        active_elapsed = time.perf_counter() - request_started
        return parsed, {
            "latency_seconds": active_elapsed if active_elapsed >= poll_elapsed else poll_elapsed,
            "attempt": attempt,
            "usage": usage_dict,
        }, final_interaction, errors

    fail(
        f"Gemini background request failed after {MAX_ATTEMPTS} create attempts: "
        f"{errors[-1]['error'] if errors else 'unknown error'}"
    )

def run(judge_id: str, verifier: str, smoke: bool, interval: float) -> int:
    load_dotenv(PROJECT_ROOT / ".env")
    dev = load_development()
    rows = select_rows(dev, verifier, smoke)
    config = JUDGES[judge_id]
    provider = config["provider"]
    model = config["model"]
    out_dir = OUTPUT_ROOT / judge_id / verifier
    out_dir.mkdir(parents=True, exist_ok=True)
    name = "smoke" if smoke else "development"
    jsonl = out_dir / f"{name}.jsonl"
    manifest = out_dir / f"{name}_manifest.json"
    pending_path = out_dir / f"{name}_pending.json"
    completed = load_completed(jsonl, judge_id, verifier)

    # Crash-safe cleanup: if success was appended but the process stopped
    # before removing the pending file, the JSONL success is authoritative.
    pending_on_disk = load_pending_state(pending_path)
    if pending_on_disk is not None:
        pending_key = _row_key_from_pending(pending_on_disk)
        if pending_key in completed:
            pending_path.unlink(missing_ok=True)
        else:
            valid_keys = {
                (int(r["outer_evaluation_fold"]), str(r["language"]).upper(),
                 str(r["query_id"]), int(r["sentence_id"]))
                for _, r in rows.iterrows()
            }
            if pending_key not in valid_keys:
                fail(
                    "Gemini pending checkpoint row is not part of the requested "
                    f"{verifier} set: {pending_key}. Inspect {pending_path}."
                )

    print("=" * 72)
    print("FAJC-RAG HOSTED VERIFIER DEVELOPMENT")
    print("=" * 72)
    print(f"Judge:          {judge_id}")
    print(f"Provider:       {provider}")
    print(f"Model:          {model}")
    print(f"Verifier:       {verifier}")
    print(f"Prompt:         {ANI_PROMPT_VERSION if verifier == 'ani' else CON_PROMPT_VERSION}")
    print(f"Mode:           {'SMOKE' if smoke else 'FULL DEVELOPMENT'}")
    print(f"Rows:           {len(rows)}")
    print(f"Completed:      {len(completed)}")
    print(f"Remaining:      {len(rows) - len(completed)}")
    print(f"Seed:           {SEED}")
    print(f"Pacing:         {interval:.2f}s")
    print("Gold sent:      NO")
    print("Calibration:    NO")
    print("Outer test:     NO")
    print("Tools/web:      DISABLED")
    print(f"Output:         {jsonl}")
    if provider == "google_gemini":
        print(f"Pending ID:     {pending_path}")
        print(f"Execution:      BACKGROUND + POLLING every {GEMINI_POLL_INTERVAL_SECONDS:.0f}s")
        print("Server storage: ENABLED (required by Gemini background interactions)")
    print()

    run_started = datetime.now(timezone.utc).isoformat()
    last_request = None
    added = 0
    stopped_quota = False
    stopped_error = False

    for position, (_, row) in enumerate(rows.iterrows(), 1):
        key = (int(row["outer_evaluation_fold"]), str(row["language"]).upper(), str(row["query_id"]), int(row["sentence_id"]))
        if key in completed:
            continue

        prompt, context_texts = build_provider_prompt(verifier, row)
        prompt_hash = sha256_text(prompt)
        context_hashes = [sha256_text(x) for x in context_texts]

        if last_request is not None:
            wait = interval - (time.perf_counter() - last_request)
            if wait > 0:
                time.sleep(wait)
        last_request = time.perf_counter()

        print(
            f"REQUEST START [{position}/{len(rows)}] "
            f"fold={key[0]} {key[1]} q={key[2]} s={key[3]}",
            flush=True,
        )

        try:
            if provider == "groq":
                decision, metadata, raw_response, retry_errors = call_groq(prompt)
            else:
                decision, metadata, raw_response, retry_errors = call_gemini(
                    prompt,
                    pending_path=pending_path,
                    row_key=key,
                    prompt_hash=prompt_hash,
                    judge_id=judge_id,
                    verifier=verifier,
                )

            record = {
                "record_type": "fajc_verifier_judgment",
                "status": "success",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "run_started_utc": run_started,
                "judge_id": judge_id,
                "provider": provider,
                "model": model,
                "verifier": verifier,
                "prompt_version": ANI_PROMPT_VERSION if verifier == "ani" else CON_PROMPT_VERSION,
                "schema_version": "fajc-verifier-schema-v1",
                "outer_evaluation_fold": key[0],
                "language": key[1],
                "query_id": key[2],
                "sentence_id": key[3],
                "verdict": decision["verdict"],
                "rationale": decision["rationale"],
                "request_latency_seconds": metadata["latency_seconds"],
                "attempts_used": metadata["attempt"],
                "retry_errors": retry_errors,
                "usage": metadata["usage"],
                "tools_enabled": False,
                "web_search_enabled": False,
                "external_retrieval_enabled": False,
                "gold_labels_sent_to_provider": False,
                "calibration_rows_sent_to_provider": False,
                "outer_test_rows_sent_to_provider": False,
                "input": {
                    "question": str(row["query"]),
                    "context_texts": context_texts,
                    "candidate_sentence": str(row["sentence"]),
                    "exact_prompt": prompt,
                    "full_request_text_sha256": prompt_hash,
                    "context_text_sha256": context_hashes,
                },
                "raw_response": raw_to_jsonable(raw_response),
            }
            append_jsonl(jsonl, record)
            completed.add(key)
            added += 1
            # Remove the single-row pending state only after the successful
            # judgment is durably appended to JSONL.
            if pending_path.exists():
                current_pending = load_pending_state(pending_path)
                if current_pending is not None and _row_key_from_pending(current_pending) == key:
                    pending_path.unlink(missing_ok=True)
            print(f"[{position}/{len(rows)}] fold={key[0]} {key[1]} q={key[2]} s={key[3]} -> {decision['verdict']} ({metadata['latency_seconds']:.2f}s)", flush=True)
        except ProviderQuotaExhausted as exc:
            stopped_quota = True
            append_jsonl(jsonl, {"record_type": "fajc_verifier_run_event", "timestamp_utc": datetime.now(timezone.utc).isoformat(), "event": "provider_quota_exhausted", "judge_id": judge_id, "provider": provider, "model": model, "verifier": verifier, "outer_evaluation_fold": key[0], "language": key[1], "query_id": key[2], "sentence_id": key[3], "message": str(exc)})
            print(f"STOPPED — provider quota exhausted: {exc}", flush=True)
            break
        except Exception as exc:
            stopped_error = True
            append_jsonl(jsonl, {"record_type": "fajc_verifier_run_event", "timestamp_utc": datetime.now(timezone.utc).isoformat(), "event": "item_error", "judge_id": judge_id, "provider": provider, "model": model, "verifier": verifier, "outer_evaluation_fold": key[0], "language": key[1], "query_id": key[2], "sentence_id": key[3], "error_type": type(exc).__name__, "error": str(exc)})
            print(f"STOPPED — unresolved row: {key}: {type(exc).__name__}: {exc}", flush=True)
            break

    remaining = len(rows) - len(completed)
    status = "PASS" if remaining == 0 else ("STOPPED_PROVIDER_QUOTA" if stopped_quota else "PARTIAL_FAILURE" if stopped_error else "INCOMPLETE")
    manifest_data = {
        "experiment_id": "EXP2_FAJC_HOSTED_VERIFIER_DEVELOPMENT",
        "status": status,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "judge_id": judge_id,
        "provider": provider,
        "model": model,
        "verifier": verifier,
        "prompt_version": ANI_PROMPT_VERSION if verifier == "ani" else CON_PROMPT_VERSION,
        "schema_version": "fajc-verifier-schema-v1",
        "development_artifact_path": str(DEVELOPMENT_PATH),
        "development_artifact_sha256": EXPECTED_SHA,
        "development_artifact_rows": EXPECTED_ARTIFACT_ROWS,
        "development_partition_rows": EXPECTED_DEVELOPMENT_ROWS,
        "smoke_mode": smoke,
        "requested_rows": len(rows),
        "successful_rows_total": len(completed),
        "successful_rows_added_this_run": added,
        "remaining_rows": remaining,
        "seed": SEED,
        "min_request_interval_seconds": interval,
        "gold_labels_loaded_by_runner": True,
        "gold_labels_sent_to_provider": False,
        "calibration_rows_sent_to_provider": False,
        "outer_test_rows_sent_to_provider": False,
        "tools_enabled": False,
        "web_search_enabled": False,
        "external_retrieval_enabled": False,
        "gemini_background_execution": provider == "google_gemini",
        "gemini_interaction_storage_enabled": provider == "google_gemini",
        "gemini_pending_checkpoint_path": str(pending_path) if provider == "google_gemini" else None,
        "output_jsonl": str(jsonl),
    }
    manifest.write_text(json.dumps(manifest_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print()
    print("=" * 72)
    print("RUN CHECKPOINT")
    print("=" * 72)
    print(f"Successful: {len(completed)} / {len(rows)}")
    print(f"Added this run: {added}")
    print(f"Remaining: {remaining}")
    print(f"JSONL: {jsonl}")
    print(f"Manifest: {manifest}")
    print(f"Status: {status}")
    print("=" * 72)
    return 2 if stopped_quota else 1 if stopped_error else 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--judge-id", required=True, choices=sorted(JUDGES))
    parser.add_argument("--verifier", required=True, choices=["ani", "con", "both"])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--min-request-interval", type=float, default=MIN_REQUEST_INTERVAL_SECONDS)
    args = parser.parse_args()
    if args.min_request_interval < 0:
        fail("--min-request-interval must be >= 0")
    verifiers = ["ani", "con"] if args.verifier == "both" else [args.verifier]
    code = 0
    for verifier in verifiers:
        code = run(args.judge_id, verifier, args.smoke, args.min_request_interval)
        if code != 0:
            break
    return code


if __name__ == "__main__":
    raise SystemExit(main())