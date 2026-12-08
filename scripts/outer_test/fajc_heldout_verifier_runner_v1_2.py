#!/usr/bin/env python3
"""FAJC-RAG held-out specialist verifier runner v1.2.

Runs one judge/verifier pair per invocation on only the audited outer-test rows
routed to ANI or CON. Reuses the project's frozen prompt and provider functions.
Does not load gold-label columns, alter routing, or calculate performance metrics.

Usage examples (from project root):
  python .\\fajc_heldout_verifier_runner_v1_2.py --judge-id local_qwen3_8b --verifier ani --preflight-only
  python .\\fajc_heldout_verifier_runner_v1_2.py --judge-id local_qwen3_8b --verifier ani --run
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # this file lives in scripts/outer_test/
if not PROJECT_ROOT.exists():
    PROJECT_ROOT = Path.cwd()

ROUTING_DIR = PROJECT_ROOT / "experiments/runs/fajc_rag/outer_test_routing_v1_2"
ROUTING_PARQUET = ROUTING_DIR / "outer_test_routing.parquet"
ROUTING_MANIFEST = ROUTING_DIR / "routing_manifest.json"
ROUTING_AUDIT = ROUTING_DIR / "routing_independent_audit.json"
FEATURE_DIR = PROJECT_ROOT / "experiments/runs/fajc_rag/outer_test_nli_features_v1_2"
FEATURE_PARQUET = FEATURE_DIR / "nli_features.parquet"
FEATURE_MANIFEST = FEATURE_DIR / "nli_feature_manifest.json"
FEATURE_AUDIT = FEATURE_DIR / "nli_outer_test_independent_audit.json"
CANONICAL = PROJECT_ROOT / "data/processed/memerag_ext_canonical.parquet"
QUERY_INDEX = PROJECT_ROOT / "data/processed/memerag_ext_query_index.parquet"
ASSIGNMENTS = PROJECT_ROOT / "splits/memerag_ext_nested_assignments.parquet"
SPLIT_MANIFEST = PROJECT_ROOT / "splits/memerag_ext_nested_manifest.json"
DEV_CAL = PROJECT_ROOT / "experiments/runs/fajc_rag/development/fajc_development_calibration.parquet"
DEV_FEATURE_AUDIT = PROJECT_ROOT / "experiments/runs/fajc_rag/router_v1_2_nli/nli_features_independent_audit.json"
CAL_POLICY_AUDIT = PROJECT_ROOT / "experiments/runs/fajc_rag/router_v1_2_nli_calibration_policy/nli_router_calibration_independent_audit.json"
RUNNER_QWEN = PROJECT_ROOT / "scripts/33_run_fajc_verifier_development.py"
RUNNER_HOSTED = PROJECT_ROOT / "scripts/35_run_fajc_hosted_verifier_development_sync.py"
OUTPUT_ROOT = PROJECT_ROOT / "experiments/runs/fajc_rag/outer_test_verifiers_v1_2"

ROUTES = {"ani": "ANI", "con": "CON"}
EXPECTED_PROMPTS = {"ani": "fajc-ani-v2-development", "con": "fajc-con-v0-development"}
SCHEMA_VERSION = "fajc-verifier-schema-v1"
JUDGES = ("local_qwen3_8b", "gemini_3_5_flash_lite", "groq_gpt_oss_120b")
KEY_COLS = ["outer_evaluation_fold", "language", "query_id", "sentence_id"]
TEXT_COLS = ["language", "query_id", "sentence_id", "query", "context_json", "sentence"]
FROZEN_THRESHOLDS = {0: 0.52, 1: 0.34, 2: 0.40, 3: 0.38, 4: 0.36}
FORBIDDEN_PROMPT_TERMS = (
    "router_target", "gold_factuality", "gold_fine_grained_factuality",
    "gold_relevance", "fajc_partition", "outer_evaluation_fold",
    "outer_fold", "routing_decision", "p_ani", "p_con", "p_none",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def jsonable(value: Any) -> Any:
    """Convert provider return values to JSON-safe data without logging secrets."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if hasattr(value, "model_dump"):
        try:
            return jsonable(value.model_dump(mode="json"))
        except Exception:
            pass
    if hasattr(value, "dict"):
        try:
            return jsonable(value.dict())
        except Exception:
            pass
    return repr(value)


def norm(value: Any) -> str:
    if value is None:
        return ""
    s = str(value).strip()
    if s.endswith(".0") and s[:-2].lstrip("-").isdigit():
        s = s[:-2]
    return s


def make_key(fold: Any, language: Any, query_id: Any, sentence_id: Any) -> tuple[int, str, str, int]:
    return (int(fold), str(language).upper(), str(query_id), int(float(sentence_id)))


def import_module(name: str, path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Required runner source is missing: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import runner source: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_runners():
    qwen = import_module("fajc_outer_qwen_runner_v1_2", RUNNER_QWEN)
    hosted = import_module("fajc_outer_hosted_runner_v1_2", RUNNER_HOSTED)
    # Importing the existing runners must not silently change the frozen prompts.
    if qwen.ANI_PROMPT_VERSION != EXPECTED_PROMPTS["ani"]:
        raise RuntimeError(f"Unexpected Qwen ANI prompt version: {qwen.ANI_PROMPT_VERSION}")
    if qwen.CON_PROMPT_VERSION != EXPECTED_PROMPTS["con"]:
        raise RuntimeError(f"Unexpected Qwen CON prompt version: {qwen.CON_PROMPT_VERSION}")
    if hosted.ANI_PROMPT_VERSION != EXPECTED_PROMPTS["ani"]:
        raise RuntimeError(f"Unexpected hosted ANI prompt version: {hosted.ANI_PROMPT_VERSION}")
    if hosted.CON_PROMPT_VERSION != EXPECTED_PROMPTS["con"]:
        raise RuntimeError(f"Unexpected hosted CON prompt version: {hosted.CON_PROMPT_VERSION}")
    if qwen.SCHEMA_VERSION != SCHEMA_VERSION:
        raise RuntimeError(f"Unexpected Qwen verifier schema: {qwen.SCHEMA_VERSION}")
    if set(qwen.RESPONSE_SCHEMA.get("required", [])) != {"verdict", "rationale"}:
        raise RuntimeError("Existing Qwen response schema differs from the frozen verdict/rationale contract")
    return qwen, hosted


def load_routing_inputs(judge_id: str, verifier: str):
    for path in (ROUTING_PARQUET, ROUTING_MANIFEST, ROUTING_AUDIT, FEATURE_PARQUET,
                 FEATURE_MANIFEST, FEATURE_AUDIT, CANONICAL, QUERY_INDEX,
                 ASSIGNMENTS, SPLIT_MANIFEST, DEV_CAL, DEV_FEATURE_AUDIT, CAL_POLICY_AUDIT):
        if not path.is_file():
            raise FileNotFoundError(f"Required audited input missing: {path}")

    route_manifest = json.loads(ROUTING_MANIFEST.read_text(encoding="utf-8"))
    route_audit = json.loads(ROUTING_AUDIT.read_text(encoding="utf-8"))
    feature_manifest = json.loads(FEATURE_MANIFEST.read_text(encoding="utf-8"))
    feature_audit = json.loads(FEATURE_AUDIT.read_text(encoding="utf-8"))
    split_manifest = json.loads(SPLIT_MANIFEST.read_text(encoding="utf-8"))
    dev_feature_audit = json.loads(DEV_FEATURE_AUDIT.read_text(encoding="utf-8"))
    cal_audit = json.loads(CAL_POLICY_AUDIT.read_text(encoding="utf-8"))

    if route_manifest.get("status") != "OUTER_TEST_ROUTING_AUDITED_PASS":
        raise RuntimeError("Routing manifest is not independently audited PASS")
    if route_audit.get("status") != "PASS" or route_audit.get("problems"):
        raise RuntimeError("Routing independent audit is not PASS or contains problems")
    if feature_manifest.get("status") != "OUTER_TEST_FEATURES_AUDITED_PASS":
        raise RuntimeError("Outer-test features are not independently audited PASS")
    if feature_audit.get("status") != "PASS" or feature_audit.get("problems"):
        raise RuntimeError("Outer-test feature audit is not PASS or contains problems")
    if split_manifest.get("status") != "PASS" or split_manifest.get("dataset") != "MEMERAG-EXT":
        raise RuntimeError("Nested split manifest is not the audited MEMERAG-EXT split")
    if dev_feature_audit.get("status") != "PASS" or dev_feature_audit.get("problems"):
        raise RuntimeError("Frozen development feature audit is not PASS")
    if cal_audit.get("status") != "PASS" or cal_audit.get("problems"):
        raise RuntimeError("Frozen calibration policy audit is not PASS")
    if route_manifest.get("gold_labels_loaded_by_runner") is not False:
        # A routing manifest normally records this as a direct field; fail closed if absent.
        if route_manifest.get("gold_label_columns_loaded") is not False:
            raise RuntimeError("Routing manifest does not affirm label embargo")

    # Read text/identity columns only. Label columns are deliberately not loaded.
    canonical = pd.read_parquet(CANONICAL, columns=TEXT_COLS).copy()
    query_index = pd.read_parquet(QUERY_INDEX, columns=["language", "query_id", "query_key", "context_group_id"]).copy()
    assignments = pd.read_parquet(ASSIGNMENTS, columns=["language", "query_id", "outer_fold"]).copy()
    routing = pd.read_parquet(ROUTING_PARQUET).copy()
    features = pd.read_parquet(FEATURE_PARQUET, columns=["language", "query_id", "sentence_id", "nli_record_id", "outer_fold"]).copy()

    for frame in (canonical, query_index, assignments, routing, features):
        frame["language"] = frame["language"].astype(str).str.upper()
        frame["query_id"] = frame["query_id"].astype(str)
    for frame in (canonical, routing, features):
        frame["sentence_id"] = frame["sentence_id"].astype(int)

    if len(canonical) != 1352 or canonical.duplicated(["language", "query_id", "sentence_id"]).any():
        raise RuntimeError("Canonical text/identity source does not have 1,352 unique sentence identities")
    if routing.duplicated(["language", "query_id", "sentence_id"]).any():
        raise RuntimeError("Routing artifact contains duplicate sentence identities")
    if features.duplicated(["language", "query_id", "sentence_id"]).any():
        raise RuntimeError("Audited feature table contains duplicate sentence identities")
    if set(routing["routing_decision"].astype(str)) - {"ANI", "CON", "NONE"}:
        raise RuntimeError("Routing table contains an unknown routing decision")
    if routing["routing_decision"].isna().any():
        raise RuntimeError("Routing decisions contain null values")
    if set(routing["routing_decision"].astype(str)) & {"ANI", "CON", "NONE"} == set():
        raise RuntimeError("Routing table has no valid routing decisions")

    fold_by_query = assignments[["language", "query_id", "outer_fold"]].copy()
    fold_by_query["outer_fold"] = fold_by_query["outer_fold"].astype(int)
    merged = canonical.merge(query_index, on=["language", "query_id"], how="left", validate="many_to_one")
    merged = merged.merge(fold_by_query, on=["language", "query_id"], how="left", validate="many_to_one")
    merged = merged.merge(
        routing[["outer_fold", "language", "query_id", "sentence_id", "routing_decision", "frozen_threshold", "policy_sha256", "router_sha256", "nli_record_id"]],
        on=["language", "query_id", "sentence_id"], how="left", validate="one_to_one", suffixes=("_source", "_route")
    )
    if merged["routing_decision"].isna().any():
        raise RuntimeError("Some canonical text rows lack a routing decision")
    if not (merged["outer_fold_source"].astype(int) == merged["outer_fold_route"].astype(int)).all():
        raise RuntimeError("Routing fold assignment differs from frozen split assignment")
    merged["outer_evaluation_fold"] = merged["outer_fold_route"].astype(int)

    eligible = merged[merged["routing_decision"].astype(str).eq(verifier.upper())].copy()
    eligible = eligible.sort_values(["outer_evaluation_fold", "language", "query_id", "sentence_id"]).reset_index(drop=True)
    if eligible.empty:
        raise RuntimeError(f"No held-out rows are routed to {verifier.upper()}; refusing to create an empty run")

    # Enforce five passages and non-empty text without reading label columns.
    parsed_contexts = []
    for row in eligible.itertuples(index=False):
        value = row.context_json
        context_obj = json.loads(value) if isinstance(value, str) else value
        if not isinstance(context_obj, list) or len(context_obj) != 5:
            raise RuntimeError(f"Expected five context passages for {row.language}/{row.query_id}/{row.sentence_id}")
        texts = []
        for i, item in enumerate(context_obj):
            if not isinstance(item, dict) or not isinstance(item.get("text"), str) or not item["text"].strip():
                raise RuntimeError(f"Invalid/empty passage {i} for {row.language}/{row.query_id}/{row.sentence_id}")
            texts.append(item["text"].strip())
        parsed_contexts.append(texts)
    eligible["_context_texts"] = parsed_contexts

    # Hashes used by manifest/lease checks.
    input_hashes = {
        "routing_parquet_sha256": sha256_file(ROUTING_PARQUET),
        "routing_manifest_sha256": sha256_file(ROUTING_MANIFEST),
        "routing_audit_sha256": sha256_file(ROUTING_AUDIT),
        "feature_parquet_sha256": sha256_file(FEATURE_PARQUET),
        "feature_manifest_sha256": sha256_file(FEATURE_MANIFEST),
        "feature_audit_sha256": sha256_file(FEATURE_AUDIT),
        "canonical_parquet_sha256": sha256_file(CANONICAL),
        "query_index_sha256": sha256_file(QUERY_INDEX),
        "split_assignments_sha256": sha256_file(ASSIGNMENTS),
        "split_manifest_sha256": sha256_file(SPLIT_MANIFEST),
        "dev_cal_sha256": sha256_file(DEV_CAL),
        "qwen_runner_source_sha256": sha256_file(RUNNER_QWEN),
        "hosted_runner_source_sha256": sha256_file(RUNNER_HOSTED),
    }
    return eligible, route_manifest, feature_manifest, input_hashes


def output_paths(judge_id: str, verifier: str) -> tuple[Path, Path]:
    folder = OUTPUT_ROOT / judge_id
    return folder / f"{verifier}.jsonl", folder / f"{verifier}_manifest.json"


def read_successful(path: Path, judge_id: str, verifier: str) -> dict[tuple[int, str, str, int], dict[str, Any]]:
    done: dict[tuple[int, str, str, int], dict[str, Any]] = {}
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception as exc:
                raise RuntimeError(f"Malformed JSONL at {path}:{line_no}: {exc}") from exc
            if rec.get("record_type") != "fajc_outer_test_verifier_judgment" or rec.get("status") != "success":
                continue
            if rec.get("judge_id") != judge_id or rec.get("verifier") != verifier:
                raise RuntimeError(f"Wrong judge/verifier in checkpoint {path}:{line_no}")
            k = make_key(rec.get("outer_evaluation_fold"), rec.get("language"), rec.get("query_id"), rec.get("sentence_id"))
            if k in done:
                raise RuntimeError(f"Duplicate successful checkpoint key {k} in {path}")
            if rec.get("prompt_version") != EXPECTED_PROMPTS[verifier]:
                raise RuntimeError(f"Prompt version mismatch in checkpoint at {path}:{line_no}")
            done[k] = rec
    return done


def expected_config(judge_id: str, verifier: str, input_hashes: dict[str, str], qwen: Any, hosted: Any, eligible: pd.DataFrame) -> dict[str, Any]:
    if judge_id == "local_qwen3_8b":
        prompt_version, system_instruction = qwen.PROMPTS[verifier]
        model = qwen.MODEL
        provider = "ollama"
        instruction_hash = sha256_text(system_instruction)
    else:
        prompt_version = EXPECTED_PROMPTS[verifier]
        instruction = hosted.ANI_INSTRUCTION if verifier == "ani" else hosted.CON_INSTRUCTION
        model = hosted.JUDGES[judge_id]["model"]
        provider = hosted.JUDGES[judge_id]["provider"]
        instruction_hash = sha256_text(instruction)
    if prompt_version != EXPECTED_PROMPTS[verifier]:
        raise RuntimeError("Selected prompt version does not match frozen protocol")
    expected_keys = [
        list(make_key(r.outer_evaluation_fold, r.language, r.query_id, r.sentence_id))
        for r in eligible.itertuples(index=False)
    ]
    return {
        "experiment_id": "EXP4_FAJC_OUTER_TEST_SPECIALIST_VERIFIERS_V1_2",
        "status": "PREFLIGHTED_PENDING_RUN",
        "run_mode": "outer_test",
        "judge_id": judge_id,
        "provider": provider,
        "model": model,
        "verifier": verifier,
        "route_required": verifier.upper(),
        "prompt_version": prompt_version,
        "prompt_instruction_sha256": instruction_hash,
        "schema_version": SCHEMA_VERSION,
        "seed": 42,
        "temperature": 0,
        "expected_routed_rows": int(len(eligible)),
        "expected_keys_sha256": sha256_text(json.dumps(expected_keys, ensure_ascii=False, separators=(",", ":"))),
        "routing_distribution_for_this_verifier": {str(k): int(v) for k, v in eligible.groupby("outer_evaluation_fold").size().items()},
        "inputs": input_hashes,
        "routing_manifest_sha256": input_hashes["routing_manifest_sha256"],
        "gold_label_columns_loaded": False,
        "gold_labels_sent_to_provider": False,
        "gold_labels_used_for_routing": False,
        "calibration_rows_sent_to_provider": False,
        "outer_test_inputs_sent_to_provider": True,
        "outer_test_labels_or_predictions_sent_to_provider": False,
        "tools_enabled": False,
        "web_search_enabled": False,
        "external_retrieval_enabled": False,
        "output_jsonl": str((OUTPUT_ROOT / judge_id / f"{verifier}.jsonl").resolve()),
        "created_utc": utc_now(),
        "note": "Specialist verifier receives only the query, five context passages and candidate sentence. Gold labels, route probabilities, routing metadata and baseline predictions are not in the provider request.",
    }


def check_or_write_manifest(manifest_path: Path, jsonl_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    # Immutable compatibility fields must match to resume. Runtime status/counts can change.
    immutable_keys = [
        "experiment_id", "run_mode", "judge_id", "provider", "model", "verifier",
        "route_required", "prompt_version", "prompt_instruction_sha256", "schema_version",
        "seed", "temperature", "expected_routed_rows", "expected_keys_sha256", "inputs",
        "routing_manifest_sha256", "gold_label_columns_loaded", "gold_labels_sent_to_provider",
        "outer_test_inputs_sent_to_provider", "outer_test_labels_or_predictions_sent_to_provider",
    ]
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        mismatches = [k for k in immutable_keys if existing.get(k) != config.get(k)]
        if mismatches:
            raise RuntimeError(f"Existing run manifest is incompatible; refusing resume. Changed fields: {mismatches}")
        config = existing
    elif jsonl_path.exists() and jsonl_path.stat().st_size > 0:
        raise RuntimeError(f"JSONL checkpoint exists without a manifest; refusing ambiguous resume: {jsonl_path}")
    config["status"] = "RUNNING"
    config["last_updated_utc"] = utc_now()
    config["successful_judgments"] = 0
    config["remaining_judgments"] = config["expected_routed_rows"]
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return config


def append_jsonl_fsync(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def build_prompt(judge_id: str, verifier: str, row: pd.Series, qwen: Any, hosted: Any):
    question = str(row["query"]).strip()
    candidate = str(row["sentence"]).strip()
    context = list(row["_context_texts"])
    if not question or not candidate or len(context) != 5:
        raise RuntimeError("Provider input has empty question/candidate or does not contain five passages")

    if judge_id == "local_qwen3_8b":
        prompt_version, instruction = qwen.PROMPTS[verifier]
        user_text = qwen.format_user_input(question, context, candidate)
        # The Qwen request uses separate system and user messages; retain both exactly.
        exact_prompt = instruction + "\n\n" + user_text
        payload_view = {"system_instruction": instruction, "user_text": user_text}
        qwen.assert_no_gold_payload({"messages": [
            {"role": "system", "content": instruction},
            {"role": "user", "content": user_text},
        ]}, user_text)
    else:
        prompt_version, _ = (EXPECTED_PROMPTS[verifier], None)
        prompt, parsed_context = hosted.build_provider_prompt(verifier, row)
        if parsed_context != context:
            raise RuntimeError("Hosted prompt builder context differs from validated source context")
        instruction = hosted.ANI_INSTRUCTION if verifier == "ani" else hosted.CON_INSTRUCTION
        user_text = prompt
        exact_prompt = prompt
        payload_view = {"user_text": prompt}
        for term in FORBIDDEN_PROMPT_TERMS:
            if term in prompt:
                raise RuntimeError(f"Forbidden routing/label metadata term appeared in provider prompt: {term}")

    if prompt_version != EXPECTED_PROMPTS[verifier]:
        raise RuntimeError(f"Unexpected prompt version for {judge_id}/{verifier}: {prompt_version}")
    return {
        "question": question,
        "context_texts": context,
        "candidate_sentence": candidate,
        "exact_prompt": exact_prompt,
        "system_instruction": instruction,
        "user_text": user_text,
        "payload_view": payload_view,
        "prompt_version": prompt_version,
        "context_text_sha256": [sha256_text(x) for x in context],
        "full_request_text_sha256": sha256_text(exact_prompt),
    }


def preflight(args: argparse.Namespace) -> tuple[Any, Any, pd.DataFrame, dict[str, Any], Path, Path]:
    print("=" * 84)
    print("FAJC OUTER-TEST SPECIALIST VERIFIER RUNNER — PREFLIGHT")
    print("One judge/verifier; frozen prompts; no labels loaded; no API calls")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Judge: {args.judge_id}; verifier: {args.verifier.upper()}")
    print("=" * 84)
    if Path.cwd().resolve() != PROJECT_ROOT.resolve():
        raise RuntimeError(f"Run from project root {PROJECT_ROOT}; current directory is {Path.cwd()}")

    qwen, hosted = load_runners()
    eligible, route_manifest, feature_manifest, hashes = load_routing_inputs(args.judge_id, args.verifier)
    out_jsonl, out_manifest = output_paths(args.judge_id, args.verifier)
    config = expected_config(args.judge_id, args.verifier, hashes, qwen, hosted, eligible)

    print("\n--- Frozen source / route checks ---")
    print(f"[PASS] Routing audit: {route_manifest.get('status')}")
    print(f"[PASS] Outer-test feature audit: {feature_manifest.get('status')}")
    print(f"[PASS] Rows eligible for {args.verifier.upper()}: {len(eligible)}")
    print(f"[PASS] Prompt version: {config['prompt_version']}")
    print(f"[PASS] Schema version: {SCHEMA_VERSION}")
    print(f"[PASS] Exact prompt-instruction SHA-256: {config['prompt_instruction_sha256']}")
    print(f"[PASS] Output JSONL: {out_jsonl}")
    print(f"[PASS] Output manifest: {out_manifest}")
    for fold, count in sorted(eligible.groupby("outer_evaluation_fold").size().items()):
        print(f"  fold {int(fold)}: {int(count)} routed {args.verifier.upper()} rows")

    # Verify output compatibility but do not create anything during preflight.
    if out_manifest.exists():
        existing = json.loads(out_manifest.read_text(encoding="utf-8"))
        for field in ("judge_id", "verifier", "prompt_version", "schema_version", "inputs", "expected_keys_sha256"):
            if existing.get(field) != config.get(field):
                raise RuntimeError(f"Existing manifest is incompatible for resume at field {field!r}")
        print("[PASS] Existing manifest matches this frozen run; resume is possible")
    elif out_jsonl.exists() and out_jsonl.stat().st_size:
        raise RuntimeError("JSONL exists without manifest; manual inspection needed before resume")
    else:
        print("[PASS] No prior output; output namespace is clear")

    if args.judge_id == "local_qwen3_8b":
        host = getattr(qwen, "OLLAMA_HOST", "(runner default)")
        print(f"Local provider endpoint configuration is available (host value suppressed: {type(host).__name__})")
    else:
        # Never print secrets. Hosted runner's call methods enforce credentials again at request time.
        hosted.load_dotenv(hosted.PROJECT_ROOT / ".env")
        if args.judge_id == "groq_gpt_oss_120b":
            key_present = bool(str(os.environ.get("GROQ_API_KEY", "")).strip())
        else:
            env_file_value = hosted.dotenv_values(hosted.PROJECT_ROOT / ".env").get("GEMINI_API_KEY")
            key_present = bool(str(env_file_value or os.environ.get("GEMINI_API_KEY") or "").strip())
        if not key_present:
            raise RuntimeError("Required provider credential is not configured (value not displayed).")
        print("[PASS] Required provider credential is configured (value not displayed)")

    print("\nPREFLIGHT PASS. No outputs written; no provider calls made.")
    return qwen, hosted, eligible, config, out_jsonl, out_manifest


def run(args: argparse.Namespace) -> int:
    qwen, hosted, eligible, config, out_jsonl, out_manifest = preflight(args)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    manifest = check_or_write_manifest(out_manifest, out_jsonl, config)
    completed = read_successful(out_jsonl, args.judge_id, args.verifier)
    eligible_by_key: dict[tuple[int, str, str, int], pd.Series] = {}
    for _, row in eligible.iterrows():
        k = make_key(row["outer_evaluation_fold"], row["language"], row["query_id"], row["sentence_id"])
        if k in eligible_by_key:
            raise RuntimeError(f"Duplicate eligible routing key: {k}")
        eligible_by_key[k] = row
    unexpected = set(completed) - set(eligible_by_key)
    if unexpected:
        raise RuntimeError(f"Checkpoint contains {len(unexpected)} successful rows not routed to {args.verifier.upper()}; refusing to continue")
    print("\n--- Execution ---")
    print(f"Successful checkpoints already present: {len(completed)} / {len(eligible)}")
    print("Provider request inputs: question + five context passages + candidate sentence only")
    print("Gold labels/label-derived fields included in provider request: NO")
    added = 0
    failures = 0
    started_utc = utc_now()
    for position, (key, row) in enumerate(eligible_by_key.items(), start=1):
        if key in completed:
            continue
        prompt_data = build_prompt(args.judge_id, args.verifier, row, qwen, hosted)
        # Never send route probabilities, thresholds, fold metadata, labels, or baseline predictions.
        request_started_utc = utc_now()
        try:
            if args.judge_id == "local_qwen3_8b":
                result = qwen.call_qwen(
                    system_instruction=prompt_data["system_instruction"],
                    user_text=prompt_data["user_text"],
                )
                parsed = result["parsed"]
                usage = (result.get("raw_response") or {}).get("usage", {})
                latency = float(result.get("latency_seconds", 0.0))
                attempts = int(result.get("attempts_used", 1))
                retry_errors = result.get("retry_errors", [])
                raw_response = result.get("raw_response")
                raw_content = result.get("raw_content")
                request_body_sha256 = result.get("request_body_sha256")
            elif args.judge_id == "groq_gpt_oss_120b":
                parsed, meta, raw_obj, errors = hosted.call_groq(prompt_data["user_text"])
                usage = meta.get("usage", {})
                latency = float(meta.get("latency_seconds", 0.0))
                attempts = int(meta.get("attempt", 1))
                retry_errors = errors
                raw_response = jsonable(raw_obj)
                raw_content = None
                request_body_sha256 = None
            else:
                parsed, meta, raw_obj, errors = hosted.call_gemini(prompt_data["user_text"])
                usage = meta.get("usage", {})
                latency = float(meta.get("latency_seconds", 0.0))
                attempts = int(meta.get("attempt", 1))
                retry_errors = errors
                raw_response = jsonable(raw_obj)
                raw_content = None
                request_body_sha256 = None

            verdict = parsed.get("verdict") if isinstance(parsed, dict) else None
            rationale = parsed.get("rationale") if isinstance(parsed, dict) else None
            if verdict not in {"Supported", "Not Supported"}:
                raise RuntimeError("Provider result has an invalid verdict")
            if not isinstance(rationale, str) or not rationale.strip():
                raise RuntimeError("Provider result has an empty rationale")

            fold, language, query_id, sentence_id = key
            record = {
                "record_type": "fajc_outer_test_verifier_judgment",
                "status": "success",
                "experiment_id": config["experiment_id"],
                "judge_id": args.judge_id,
                "provider": config["provider"],
                "model": config["model"],
                "verifier": args.verifier,
                "prompt_version": config["prompt_version"],
                "schema_version": SCHEMA_VERSION,
                "outer_evaluation_fold": fold,
                "language": language,
                "query_id": query_id,
                "sentence_id": sentence_id,
                "query_key": str(row["query_key"]),
                "context_group_id": str(row["context_group_id"]),
                "routing_decision": args.verifier.upper(),
                "frozen_threshold": float(row["frozen_threshold"]),
                "policy_sha256": str(row["policy_sha256"]),
                "router_sha256": str(row["router_sha256"]),
                "verdict": verdict,
                "rationale": rationale.strip(),
                "timestamp_utc": utc_now(),
                "run_started_utc": started_utc,
                "request_started_utc": request_started_utc,
                "seed": 42,
                "temperature": 0,
                "latency_seconds": latency,
                "attempts_used": attempts,
                "retry_errors": jsonable(retry_errors),
                "usage": jsonable(usage),
                "request_body_sha256": request_body_sha256,
                "gold_label_columns_loaded": False,
                "gold_labels_sent_to_provider": False,
                "calibration_rows_sent_to_provider": False,
                "outer_test_inputs_sent_to_provider": True,
                "outer_test_labels_or_predictions_sent_to_provider": False,
                "tools_enabled": False,
                "web_search_enabled": False,
                "external_retrieval_enabled": False,
                "input": {
                    "question": prompt_data["question"],
                    "context_texts": prompt_data["context_texts"],
                    "candidate_sentence": prompt_data["candidate_sentence"],
                    "exact_prompt": prompt_data["exact_prompt"],
                    "system_instruction": prompt_data["system_instruction"],
                    "user_text": prompt_data["user_text"],
                    "full_request_text_sha256": prompt_data["full_request_text_sha256"],
                    "context_text_sha256": prompt_data["context_text_sha256"],
                },
                "raw_response": jsonable(raw_response),
            }
            if raw_content is not None:
                record["raw_content"] = str(raw_content)
            append_jsonl_fsync(out_jsonl, record)
            completed[key] = record
            added += 1
            print(f"SUCCESS [{len(completed)}/{len(eligible)}] fold={fold} {language}/{query_id}/s{sentence_id} verdict={verdict}", flush=True)
        except KeyboardInterrupt:
            manifest["status"] = "INTERRUPTED_RESUMABLE"
            manifest["successful_judgments"] = len(completed)
            manifest["remaining_judgments"] = len(eligible) - len(completed)
            manifest["last_updated_utc"] = utc_now()
            manifest["added_this_run"] = added
            manifest["failures_this_run"] = failures
            out_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print("Interrupted. Successful JSONL checkpoints are fsynced; rerun same command to resume.", flush=True)
            return 130
        except Exception as exc:
            failures += 1
            fold, language, query_id, sentence_id = key
            failure_record = {
                "record_type": "fajc_outer_test_verifier_failure",
                "status": "failure",
                "experiment_id": config["experiment_id"],
                "judge_id": args.judge_id,
                "provider": config["provider"],
                "model": config["model"],
                "verifier": args.verifier,
                "prompt_version": config["prompt_version"],
                "schema_version": SCHEMA_VERSION,
                "outer_evaluation_fold": fold,
                "language": language,
                "query_id": query_id,
                "sentence_id": sentence_id,
                "timestamp_utc": utc_now(),
                "error_type": type(exc).__name__,
                "error": str(exc)[:2000],
                "gold_labels_sent_to_provider": False,
                "outer_test_inputs_sent_to_provider": True,
                "outer_test_labels_or_predictions_sent_to_provider": False,
            }
            append_jsonl_fsync(out_jsonl, failure_record)
            print(f"FAILURE fold={fold} {language}/{query_id}/s{sentence_id}: {type(exc).__name__}: {str(exc)[:300]}", flush=True)
            # Fail closed instead of sweeping onward after any provider/schema failure.
            manifest["status"] = "STOPPED_ON_ERROR_RESUMABLE"
            manifest["successful_judgments"] = len(completed)
            manifest["remaining_judgments"] = len(eligible) - len(completed)
            manifest["last_updated_utc"] = utc_now()
            manifest["added_this_run"] = added
            manifest["failures_this_run"] = failures
            manifest["last_error_type"] = type(exc).__name__
            out_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            return 2

        # Persist a resumable checkpoint manifest after every successful record.
        manifest["status"] = "RUNNING"
        manifest["successful_judgments"] = len(completed)
        manifest["remaining_judgments"] = len(eligible) - len(completed)
        manifest["last_updated_utc"] = utc_now()
        manifest["added_this_run"] = added
        manifest["failures_this_run"] = failures
        manifest["max_new_requests_this_invocation"] = args.max_new_requests
        manifest["last_successful_key"] = list(key)
        out_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        if args.max_new_requests is not None and added >= args.max_new_requests:
            break

    final_status = "OUTER_TEST_VERIFIER_COMPLETE_PENDING_INDEPENDENT_AUDIT" if len(completed) == len(eligible) else "PARTIAL_RESUMABLE"
    manifest["status"] = final_status
    manifest["successful_judgments"] = len(completed)
    manifest["remaining_judgments"] = len(eligible) - len(completed)
    manifest["last_updated_utc"] = utc_now()
    manifest["added_this_run"] = added
    manifest["failures_this_run"] = failures
    manifest["max_new_requests_this_invocation"] = args.max_new_requests
    out_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\n" + "=" * 84)
    print(f"Run status: {final_status}")
    print(f"Successful judgments: {len(completed)}/{len(eligible)}; added this run: {added}; failures: {failures}")
    print(f"JSONL checkpoint: {out_jsonl}")
    print(f"Manifest: {out_manifest}")
    print("No gold labels or baseline predictions were sent to providers.")
    print("Do not calculate held-out performance until the separate output audit passes.")
    if final_status == "OUTER_TEST_VERIFIER_COMPLETE_PENDING_INDEPENDENT_AUDIT":
        return 0
    if args.max_new_requests is not None and added >= args.max_new_requests:
        print("Request limit reached intentionally; the checkpoint is resumable.")
        return 0
    return 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--judge-id", required=True, choices=JUDGES)
    parser.add_argument("--verifier", required=True, choices=("ani", "con"))
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--preflight-only", action="store_true")
    modes.add_argument("--run", action="store_true")
    parser.add_argument(
        "--max-new-requests", type=int, default=None,
        help="Optional cap on new provider calls in this invocation (e.g. 1 for a single-call smoke check). The run remains resumable.",
    )
    parser.add_argument("--version", action="version", version="FAJC held-out verifier runner v1.2")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.max_new_requests is not None and args.max_new_requests < 1:
        raise SystemExit("--max-new-requests must be a positive integer")
    if args.preflight_only and args.max_new_requests is not None:
        raise SystemExit("--max-new-requests applies only with --run")
    try:
        if args.preflight_only:
            preflight(args)
            return 0
        return run(args)
    except Exception as exc:
        print(f"PREFLIGHT/RUN BLOCKED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
