"""FAJC-RAG hosted verifier development runner with synchronous Gemini calls.

Execution v5: Gemini requests are synchronous; no background polling is used.
A separate output namespace protects all prior hosted-run artifacts.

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
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NoReturn

import pandas as pd
from dotenv import load_dotenv, dotenv_values


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
DEVELOPMENT_PATH = PROJECT_ROOT / "experiments" / "runs" / "fajc_rag" / "development" / "fajc_development_calibration.parquet"
FAJC_RUNNER_PATH = PROJECT_ROOT / "scripts" / "33_run_fajc_verifier_development.py"
OUTPUT_ROOT = PROJECT_ROOT / "experiments" / "runs" / "fajc_rag" / "verifier_development" / "hosted"
GEMINI_SYNC_OUTPUT_ROOT = PROJECT_ROOT / "experiments" / "runs" / "fajc_rag" / "verifier_development" / "hosted_synchronous_restart"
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


def _extract_gemini_output(payload: dict[str, Any]) -> str:
    """Read the final text from either a convenience field or REST steps."""
    direct = payload.get("output_text")
    if isinstance(direct, str) and direct.strip():
        return direct.strip()

    pieces: list[str] = []
    for step in payload.get("steps", []):
        if not isinstance(step, dict) or step.get("type") != "model_output":
            continue
        for part in step.get("content", []):
            if isinstance(part, dict) and part.get("type") == "text":
                text = part.get("text")
                if isinstance(text, str):
                    pieces.append(text)
    return "".join(pieces).strip()


def _gemini_response_format() -> dict[str, Any]:
    return {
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


def _gemini_http_error(exc: urllib.error.HTTPError) -> RuntimeError:
    body = exc.read().decode("utf-8", errors="replace")
    try:
        data = json.loads(body)
        error = data.get("error", {}) if isinstance(data, dict) else {}
        message = error.get("message", body or exc.reason)
    except Exception:
        message = body or exc.reason
    return RuntimeError(f"Gemini synchronous HTTP {exc.code}: {message}")


def call_gemini(prompt: str):
    """Submit a synchronous Gemini Interaction and parse its completed result.

    This deliberately avoids background=true and does not call the failing
    Interaction retrieval endpoint. Each returned judgment is appended to the
    JSONL checkpoint by run() immediately after validation.
    """
    # Read the current .env value directly so an old process-level variable
    # cannot silently override the new key the user has just saved.
    env_key = dotenv_values(PROJECT_ROOT / ".env").get("GEMINI_API_KEY")
    key = str(env_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not key:
        fail("GEMINI_API_KEY is missing from the project .env or process environment.")

    body = {
        "model": JUDGES["gemini_3_5_flash_lite"]["model"],
        "input": prompt,
        "response_format": _gemini_response_format(),
        "generation_config": {
            "thinking_level": GEMINI_THINKING_LEVEL,
            "max_output_tokens": GEMINI_MAX_OUTPUT_TOKENS,
            "seed": SEED,
        },
        "store": False,
        # background is omitted intentionally: the request is synchronous.
    }
    encoded_body = json.dumps(body, ensure_ascii=False).encode("utf-8")
    errors: list[dict[str, Any]] = []
    for attempt in range(1, MAX_ATTEMPTS + 1):
        request = urllib.request.Request(
            GEMINI_INTERACTIONS_API_ROOT,
            data=encoded_body,
            headers={
                "x-goog-api-key": key,
                "Api-Revision": GEMINI_API_REVISION,
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
                status_code = response.status
                raw_text = response.read().decode("utf-8", errors="replace")
            payload = json.loads(raw_text)
            latency = time.perf_counter() - started

            if status_code < 200 or status_code >= 300:
                raise RuntimeError(f"Gemini synchronous HTTP {status_code}: {raw_text}")
            if not isinstance(payload, dict):
                raise ValueError("Gemini synchronous response was not a JSON object.")
            state = str(payload.get("status", "unknown")).strip().lower()
            if state != "completed":
                raise RuntimeError(
                    f"Synchronous Gemini request returned status={state}; expected completed."
                )

            output_text = _extract_gemini_output(payload)
            if not output_text:
                raise ValueError("Gemini completed response contained no extractable text.")
            parsed = validate_decision(json.loads(output_text))
            usage = payload.get("usage")
            usage_dict = dict(usage) if isinstance(usage, dict) else {}
            return (
                parsed,
                {"latency_seconds": latency, "attempt": attempt, "usage": usage_dict},
                payload,
                errors,
            )

        except urllib.error.HTTPError as exc:
            err = _gemini_http_error(exc)
            message = str(err).lower()
            if rate_limited(err) and any(
                marker in message for marker in
                ("tokens per day", "tpd", "requests per day", "requests/day", "rpd")
            ):
                raise ProviderQuotaExhausted(str(err)) from exc
            errors.append({"attempt": attempt, "error_type": type(err).__name__, "error": str(err)})
        except Exception as exc:
            if isinstance(exc, ProviderQuotaExhausted):
                raise
            errors.append({"attempt": attempt, "error_type": type(exc).__name__, "error": str(exc)})

        if attempt < MAX_ATTEMPTS:
            # Retain the project runner's established bounded backoff policy.
            time.sleep(BACKOFF_SECONDS * (2 ** (attempt - 1)))

    fail(f"Gemini synchronous request failed after {MAX_ATTEMPTS} attempts: {errors[-1]['error']}")


def run(judge_id: str, verifier: str, smoke: bool, interval: float) -> int:
    load_dotenv(PROJECT_ROOT / ".env")
    dev = load_development()
    rows = select_rows(dev, verifier, smoke)
    config = JUDGES[judge_id]
    provider = config["provider"]
    model = config["model"]
    active_output_root = GEMINI_SYNC_OUTPUT_ROOT if provider == "google_gemini" else OUTPUT_ROOT
    out_dir = active_output_root / judge_id / verifier
    out_dir.mkdir(parents=True, exist_ok=True)
    name = "smoke" if smoke else "development"
    jsonl = out_dir / f"{name}.jsonl"
    manifest = out_dir / f"{name}_manifest.json"
    completed = load_completed(jsonl, judge_id, verifier)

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
        print("Execution:      SYNCHRONOUS REQUEST/RESPONSE")
        print("Background:     DISABLED")
        print("Polling:        DISABLED")
        print("Server storage: DISABLED")
        print("Output namespace: hosted_synchronous_restart (existing runs preserved)")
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
                decision, metadata, raw_response, retry_errors = call_gemini(prompt)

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
        "gemini_execution_mode": "synchronous" if provider == "google_gemini" else None,
        "gemini_background_execution": False if provider == "google_gemini" else None,
        "gemini_interaction_storage_enabled": False if provider == "google_gemini" else None,
        "gemini_pending_checkpoint_path": None,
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