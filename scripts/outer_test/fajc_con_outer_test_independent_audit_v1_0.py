#!/usr/bin/env python3
"""Independent audit for FAJC-RAG outer-test CON specialist verifier outputs v1.0.

Read-only with respect to experiment artifacts. The --run mode writes only a
separate audit JSON/Markdown report; it never edits verifier JSONL files,
manifests, routing artifacts, labels, or model outputs.

Run from the project root:
  python .\\fajc_con_outer_test_independent_audit_v1_0.py --preflight-only
  python .\\fajc_con_outer_test_independent_audit_v1_0.py --run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path.cwd()
RUN_ROOT = PROJECT_ROOT / "experiments/runs/fajc_rag"
ROUTING_DIR = RUN_ROOT / "outer_test_routing_v1_2"
ROUTING_PARQUET = ROUTING_DIR / "outer_test_routing.parquet"
ROUTING_MANIFEST = ROUTING_DIR / "routing_manifest.json"
ROUTING_AUDIT = ROUTING_DIR / "routing_independent_audit.json"
FEATURE_DIR = RUN_ROOT / "outer_test_nli_features_v1_2"
FEATURE_PARQUET = FEATURE_DIR / "nli_features.parquet"
FEATURE_MANIFEST = FEATURE_DIR / "nli_feature_manifest.json"
FEATURE_AUDIT = FEATURE_DIR / "nli_outer_test_independent_audit.json"
OUTPUT_ROOT = RUN_ROOT / "outer_test_verifiers_v1_2"
AUDIT_ROOT = RUN_ROOT / "outer_test_verifier_audits_v1_2"

JUDGES = {
    "local_qwen3_8b": {"provider": "ollama", "model": "qwen3:8b"},
    "gemini_3_5_flash_lite": {"provider": "google_gemini", "model": "gemini-3.5-flash-lite"},
    "groq_gpt_oss_120b": {"provider": "groq", "model": "openai/gpt-oss-120b"},
}
VERIFIER = "con"
ROUTE = "CON"
PROMPT_VERSION = "fajc-con-v0-development"
PROMPT_INSTRUCTION_SHA256 = "03136fe8aa89f55676c7758d65b313264f7326f5136c2e6ff421e75c0c1445d3"
SCHEMA_VERSION = "fajc-verifier-schema-v1"
EXPERIMENT_ID = "EXP4_FAJC_OUTER_TEST_SPECIALIST_VERIFIERS_V1_2"
EXPECTED_ROWS = 176
EXPECTED_FOLD_COUNTS = {0: 18, 1: 46, 2: 32, 3: 27, 4: 53}
VALID_VERDICTS = {"Supported", "Not Supported"}
FORBIDDEN_PROMPT_TERMS = (
    "router_target", "gold_factuality", "gold_fine_grained_factuality",
    "gold_relevance", "fajc_partition", "outer_evaluation_fold",
    "outer_fold", "routing_decision", "p_ani", "p_con", "p_none",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def make_key(fold: Any, language: Any, query_id: Any, sentence_id: Any) -> tuple[int, str, str, int]:
    return (int(fold), str(language).upper(), str(query_id), int(float(sentence_id)))


def key_list(key: tuple[int, str, str, int]) -> list[Any]:
    return [key[0], key[1], key[2], key[3]]


def parse_utc(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            return None
        return parsed
    except Exception:
        return None


class Audit:
    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []
        self.problems: list[str] = []
        self.judge_results: dict[str, Any] = {}
        self.aggregates: dict[str, dict[str, Any]] = {}

    def check(self, name: str, ok: bool, detail: str = "", *, aggregate: bool = False) -> None:
        if aggregate:
            item = self.aggregates.setdefault(name, {"total": 0, "failed": 0, "sample_failures": []})
            item["total"] += 1
            if not ok:
                item["failed"] += 1
                if len(item["sample_failures"]) < 3:
                    item["sample_failures"].append(detail or "check failed")
            return
        self.checks.append({"name": name, "status": "PASS" if ok else "FAIL", "detail": detail})
        if not ok:
            self.problems.append(f"{name}: {detail or 'check failed'}")
        print(f"[{ 'PASS' if ok else 'FAIL' }] {name}" + (f" — {detail}" if detail else ""))

    def flush_aggregates(self) -> None:
        for name, item in self.aggregates.items():
            failed = item["failed"]
            detail = f"checked={item['total']}; failures={failed}"
            if item["sample_failures"]:
                detail += "; samples=" + " | ".join(item["sample_failures"])
            self.check(name, failed == 0, detail)
        self.aggregates.clear()


def required_paths() -> list[Path]:
    fixed = [
        ROUTING_PARQUET, ROUTING_MANIFEST, ROUTING_AUDIT,
        FEATURE_PARQUET, FEATURE_MANIFEST, FEATURE_AUDIT,
        PROJECT_ROOT / "data/processed/memerag_ext_canonical.parquet",
        PROJECT_ROOT / "data/processed/memerag_ext_query_index.parquet",
        PROJECT_ROOT / "splits/memerag_ext_nested_assignments.parquet",
        PROJECT_ROOT / "splits/memerag_ext_nested_manifest.json",
        RUN_ROOT / "development/fajc_development_calibration.parquet",
        PROJECT_ROOT / "scripts/33_run_fajc_verifier_development.py",
        PROJECT_ROOT / "scripts/35_run_fajc_hosted_verifier_development_sync.py",
    ]
    for judge in JUDGES:
        fixed.extend([OUTPUT_ROOT / judge / "con.jsonl", OUTPUT_ROOT / judge / "con_manifest.json"])
    return fixed


def compute_input_hashes() -> dict[str, str]:
    paths = {
        "routing_parquet_sha256": ROUTING_PARQUET,
        "routing_manifest_sha256": ROUTING_MANIFEST,
        "routing_audit_sha256": ROUTING_AUDIT,
        "feature_parquet_sha256": FEATURE_PARQUET,
        "feature_manifest_sha256": FEATURE_MANIFEST,
        "feature_audit_sha256": FEATURE_AUDIT,
        "canonical_parquet_sha256": PROJECT_ROOT / "data/processed/memerag_ext_canonical.parquet",
        "query_index_sha256": PROJECT_ROOT / "data/processed/memerag_ext_query_index.parquet",
        "split_assignments_sha256": PROJECT_ROOT / "splits/memerag_ext_nested_assignments.parquet",
        "split_manifest_sha256": PROJECT_ROOT / "splits/memerag_ext_nested_manifest.json",
        "dev_cal_sha256": RUN_ROOT / "development/fajc_development_calibration.parquet",
        "qwen_runner_source_sha256": PROJECT_ROOT / "scripts/33_run_fajc_verifier_development.py",
        "hosted_runner_source_sha256": PROJECT_ROOT / "scripts/35_run_fajc_hosted_verifier_development_sync.py",
    }
    return {name: sha256_file(path) for name, path in paths.items()}


def validate_prompt_input(record: dict[str, Any], judge_id: str, audit: Audit, prefix: str) -> None:
    inp = record.get("input")
    if not isinstance(inp, dict):
        audit.check(f"{prefix}: input object present", False, "input is missing or not an object", aggregate=True)
        return

    required = {
        "question", "context_texts", "candidate_sentence", "exact_prompt",
        "system_instruction", "user_text", "full_request_text_sha256", "context_text_sha256",
    }
    missing = sorted(required - set(inp))
    audit.check(f"{prefix}: input schema", not missing, f"missing={missing}" if missing else "", aggregate=True)

    question = inp.get("question")
    candidate = inp.get("candidate_sentence")
    contexts = inp.get("context_texts")
    exact_prompt = inp.get("exact_prompt")
    system_instruction = inp.get("system_instruction")
    user_text = inp.get("user_text")
    audit.check(f"{prefix}: question/candidate nonempty", isinstance(question, str) and bool(question.strip()) and isinstance(candidate, str) and bool(candidate.strip()), aggregate=True)
    audit.check(f"{prefix}: exactly five nonempty context passages", isinstance(contexts, list) and len(contexts) == 5 and all(isinstance(x, str) and x.strip() for x in contexts), aggregate=True)
    audit.check(f"{prefix}: prompt strings present", all(isinstance(x, str) and x for x in (exact_prompt, system_instruction, user_text)), aggregate=True)

    if isinstance(system_instruction, str):
        got = sha256_text(system_instruction)
        audit.check(f"{prefix}: frozen CON instruction hash", got == PROMPT_INSTRUCTION_SHA256, got, aggregate=True)
    else:
        audit.check(f"{prefix}: frozen CON instruction hash", False, "system_instruction missing", aggregate=True)
    if isinstance(exact_prompt, str):
        got = sha256_text(exact_prompt)
        audit.check(f"{prefix}: full request prompt hash", inp.get("full_request_text_sha256") == got, got, aggregate=True)
        if judge_id == "local_qwen3_8b" and isinstance(system_instruction, str) and isinstance(user_text, str):
            audit.check(f"{prefix}: Qwen prompt composition", exact_prompt == system_instruction + "\n\n" + user_text, aggregate=True)
        elif judge_id != "local_qwen3_8b" and isinstance(user_text, str):
            audit.check(f"{prefix}: hosted prompt composition", exact_prompt == user_text, aggregate=True)
        lower_prompt = exact_prompt.lower()
        forbidden_found = [term for term in FORBIDDEN_PROMPT_TERMS if term in lower_prompt]
        audit.check(f"{prefix}: no routing/gold metadata in prompt", not forbidden_found, f"found={forbidden_found}" if forbidden_found else "", aggregate=True)
    else:
        audit.check(f"{prefix}: full request prompt hash", False, "exact_prompt missing", aggregate=True)

    hashes = inp.get("context_text_sha256")
    if isinstance(contexts, list) and isinstance(hashes, list) and len(contexts) == 5 and len(hashes) == 5:
        recomputed = [sha256_text(x) for x in contexts]
        audit.check(f"{prefix}: context passage hashes", hashes == recomputed, aggregate=True)
    else:
        audit.check(f"{prefix}: context passage hashes", False, "context/hash lists must both contain five entries", aggregate=True)

    forbidden_keys = [k for k in inp if any(word in str(k).lower() for word in ("gold", "label", "router", "routing", "fold", "probability", "baseline"))]
    audit.check(f"{prefix}: no label/routing fields in provider input object", not forbidden_keys, f"found={forbidden_keys}" if forbidden_keys else "", aggregate=True)


def check_record_flags(record: dict[str, Any], success: bool, prefix: str, audit: Audit) -> None:
    expected = {
        "gold_labels_sent_to_provider": False,
        "outer_test_inputs_sent_to_provider": True,
        "outer_test_labels_or_predictions_sent_to_provider": False,
    }
    if success:
        expected.update({
            "gold_label_columns_loaded": False,
            "calibration_rows_sent_to_provider": False,
            "tools_enabled": False,
            "web_search_enabled": False,
            "external_retrieval_enabled": False,
        })
    for field, value in expected.items():
        audit.check(f"{prefix}: {field}", record.get(field) is value, f"observed={record.get(field)!r}; expected={value!r}", aggregate=True)

def audit_judge(judge_id: str, expected_rows: dict[tuple[int, str, str, int], dict[str, Any]],
                input_hashes: dict[str, str], audit: Audit) -> dict[str, Any]:
    folder = OUTPUT_ROOT / judge_id
    jsonl_path = folder / "con.jsonl"
    manifest_path = folder / "con_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    prefix = judge_id
    expected_model = JUDGES[judge_id]
    immutable_checks = {
        "experiment_id": EXPERIMENT_ID,
        "run_mode": "outer_test",
        "judge_id": judge_id,
        "provider": expected_model["provider"],
        "model": expected_model["model"],
        "verifier": VERIFIER,
        "route_required": ROUTE,
        "prompt_version": PROMPT_VERSION,
        "prompt_instruction_sha256": PROMPT_INSTRUCTION_SHA256,
        "schema_version": SCHEMA_VERSION,
        "seed": 42,
        "temperature": 0,
        "expected_routed_rows": EXPECTED_ROWS,
        "expected_keys_sha256": EXPECTED_KEYS_SHA256,
        "routing_distribution_for_this_verifier": {str(k): int(v) for k, v in EXPECTED_FOLD_COUNTS.items()},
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
    }
    for field, expected in immutable_checks.items():
        audit.check(f"{prefix}: manifest {field}", manifest.get(field) == expected, f"observed={manifest.get(field)!r}; expected={expected!r}")
    audit.check(f"{prefix}: manifest status", manifest.get("status") == "OUTER_TEST_VERIFIER_COMPLETE_PENDING_INDEPENDENT_AUDIT", str(manifest.get("status")))
    audit.check(f"{prefix}: manifest successful count", manifest.get("successful_judgments") == EXPECTED_ROWS, str(manifest.get("successful_judgments")))
    audit.check(f"{prefix}: manifest remaining count", manifest.get("remaining_judgments") == 0, str(manifest.get("remaining_judgments")))
    audit.check(f"{prefix}: manifest input hashes", manifest.get("inputs") == input_hashes)

    try:
        recorded_output = Path(str(manifest.get("output_jsonl", "")))
        output_matches = recorded_output.resolve() == jsonl_path.resolve()
        audit.check(f"{prefix}: manifest output path", output_matches, f"observed={recorded_output}; expected={jsonl_path}")
    except Exception as exc:
        audit.check(f"{prefix}: manifest output path", False, str(exc))

    records: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                audit.check(f"{prefix}: no blank JSONL line {line_no}", False)
                continue
            try:
                rec = json.loads(line)
                if not isinstance(rec, dict):
                    raise ValueError("JSONL record is not an object")
                records.append(rec)
            except Exception as exc:
                audit.check(f"{prefix}: JSONL parse line {line_no}", False, str(exc))

    success_by_key: dict[tuple[int, str, str, int], dict[str, Any]] = {}
    failure_by_key: dict[tuple[int, str, str, int], list[dict[str, Any]]] = defaultdict(list)
    unexpected_types: list[str] = []
    invalid_keys: list[str] = []

    for idx, record in enumerate(records, 1):
        rprefix = f"{prefix}: record {idx}"
        record_type = record.get("record_type")
        status = record.get("status")
        try:
            key = make_key(record.get("outer_evaluation_fold"), record.get("language"), record.get("query_id"), record.get("sentence_id"))
        except Exception as exc:
            invalid_keys.append(f"record {idx}: {exc}")
            continue
        if key not in expected_rows:
            invalid_keys.append(f"record {idx}: unexpected identity {key}")
        record_kind = "success record" if status == "success" else "failure record"
        aggregate_prefix = f"{prefix}: {record_kind}"
        audit.check(f"{aggregate_prefix}: judge/verifier identity", record.get("judge_id") == judge_id and record.get("verifier") == VERIFIER, f"observed={record.get('judge_id')}/{record.get('verifier')}", aggregate=True)
        audit.check(f"{aggregate_prefix}: prompt/schema version", record.get("prompt_version") == PROMPT_VERSION and record.get("schema_version") == SCHEMA_VERSION, f"observed={record.get('prompt_version')}/{record.get('schema_version')}", aggregate=True)
        audit.check(f"{aggregate_prefix}: provider/model", record.get("provider") == expected_model["provider"] and record.get("model") == expected_model["model"], f"observed={record.get('provider')}/{record.get('model')}", aggregate=True)
        audit.check(f"{aggregate_prefix}: experiment id", record.get("experiment_id") == EXPERIMENT_ID, str(record.get("experiment_id")), aggregate=True)
        check_record_flags(record, status == "success", aggregate_prefix, audit)

        if record_type == "fajc_outer_test_verifier_judgment" and status == "success":
            if key in success_by_key:
                audit.check(f"{rprefix}: unique successful identity", False, str(key))
            else:
                success_by_key[key] = record
            audit.check(f"{prefix}: successful verdict validity", record.get("verdict") in VALID_VERDICTS, repr(record.get("verdict")), aggregate=True)
            audit.check(f"{prefix}: successful rationale nonempty", isinstance(record.get("rationale"), str) and bool(record["rationale"].strip()), aggregate=True)
            expected_row = expected_rows.get(key)
            if expected_row is not None:
                compare_fields = {
                    "query_key": expected_row.get("query_key"),
                    "context_group_id": expected_row.get("context_group_id"),
                    "routing_decision": ROUTE,
                    "frozen_threshold": float(expected_row.get("frozen_threshold")),
                    "policy_sha256": expected_row.get("policy_sha256"),
                    "router_sha256": expected_row.get("router_sha256"),
                }
                for field, exp in compare_fields.items():
                    observed = record.get(field)
                    if isinstance(exp, float):
                        ok = isinstance(observed, (int, float)) and abs(float(observed) - exp) <= 1e-12
                    else:
                        ok = observed == exp
                    audit.check(f"{prefix}: successful route provenance {field}", ok, f"observed={observed!r}; expected={exp!r}", aggregate=True)
            audit.check(f"{prefix}: successful outer fold field", record.get("outer_evaluation_fold") == key[0], aggregate=True)
            audit.check(f"{prefix}: successful seed/temperature", record.get("seed") == 42 and record.get("temperature") == 0, f"observed={record.get('seed')}/{record.get('temperature')}", aggregate=True)
            allowed_label_metadata = {"gold_label_columns_loaded", "gold_labels_sent_to_provider", "calibration_rows_sent_to_provider", "outer_test_labels_or_predictions_sent_to_provider"}
            unexpected_label_keys = [k for k in record if ("gold" in str(k).lower() or "label" in str(k).lower()) and k not in allowed_label_metadata]
            audit.check(f"{prefix}: no label-derived record fields", not unexpected_label_keys, f"found={unexpected_label_keys}" if unexpected_label_keys else "", aggregate=True)
            audit.check(f"{prefix}: successful timestamp valid", parse_utc(record.get("timestamp_utc")) is not None, str(record.get("timestamp_utc")), aggregate=True)
            validate_prompt_input(record, judge_id, audit, f"{prefix}: success record")
        elif record_type == "fajc_outer_test_verifier_failure" and status == "failure":
            failure_by_key[key].append(record)
            audit.check(f"{prefix}: failure error information", isinstance(record.get("error_type"), str) and bool(record.get("error_type")) and isinstance(record.get("error"), str) and bool(record.get("error")), aggregate=True)
            failure_time = parse_utc(record.get("timestamp_utc"))
            audit.check(f"{prefix}: failure timestamp valid", failure_time is not None, str(record.get("timestamp_utc")), aggregate=True)
        else:
            unexpected_types.append(f"record {idx}: {record_type}/{status}")

    audit.check(f"{prefix}: no malformed/unexpected identities", not invalid_keys, "; ".join(invalid_keys[:5]) if invalid_keys else "none")
    audit.check(f"{prefix}: only judgment-success/failure record types", not unexpected_types, "; ".join(unexpected_types[:5]) if unexpected_types else "none")
    audit.check(f"{prefix}: successful judgment count", len(success_by_key) == EXPECTED_ROWS, str(len(success_by_key)))
    audit.check(f"{prefix}: exact successful route coverage", set(success_by_key) == set(expected_rows), f"missing={len(set(expected_rows)-set(success_by_key))}; unexpected={len(set(success_by_key)-set(expected_rows))}")

    duplicate_successes = sum(1 for r in records if r.get("record_type") == "fajc_outer_test_verifier_judgment" and r.get("status") == "success") - len(success_by_key)
    audit.check(f"{prefix}: zero duplicate successful records", duplicate_successes == 0, str(duplicate_successes))

    # Every failed attempt is retained as history and must be followed by one successful final judgment.
    failure_count = sum(len(v) for v in failure_by_key.values())
    failures_without_success = sorted(k for k in failure_by_key if k not in success_by_key)
    audit.check(f"{prefix}: failed attempts all recovered", not failures_without_success, f"unrecovered={failures_without_success[:5]}" if failures_without_success else "all have successful final judgment")
    chronology_problems = []
    for key, failures in failure_by_key.items():
        success = success_by_key.get(key)
        if success is None:
            continue
        success_time = parse_utc(success.get("timestamp_utc"))
        for failure in failures:
            failure_time = parse_utc(failure.get("timestamp_utc"))
            if failure_time is None or success_time is None or not failure_time < success_time:
                chronology_problems.append(key)
    audit.check(f"{prefix}: failures precede successful recovery", not chronology_problems, f"problems={chronology_problems[:5]}" if chronology_problems else "all recovered chronologically")

    result = {
        "judge_id": judge_id,
        "provider": expected_model["provider"],
        "model": expected_model["model"],
        "jsonl_path": str(jsonl_path),
        "jsonl_sha256": sha256_file(jsonl_path),
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "total_jsonl_records": len(records),
        "successful_judgments": len(success_by_key),
        "unique_successful_identities": len(success_by_key),
        "failure_history_records": failure_count,
        "failure_history_by_type": dict(Counter(r.get("error_type", "unknown") for values in failure_by_key.values() for r in values)),
        "failures_without_successful_recovery": len(failures_without_success),
        "duplicate_successful_records": duplicate_successes,
        "missing_successful_identities": len(set(expected_rows) - set(success_by_key)),
    }
    audit.judge_results[judge_id] = result
    print(f"\n{judge_id} summary: {len(success_by_key)} success; {failure_count} failure-history records; {duplicate_successes} duplicate successful records")
    return result


def build_audit(args: argparse.Namespace) -> tuple[Audit, dict[str, Any]]:
    audit = Audit()
    print("=" * 86)
    print("FAJC OUTER-TEST CON SPECIALIST VERIFIER — INDEPENDENT AUDIT v1.0")
    print("Read-only audit; no labels loaded; no model/API calls")
    print(f"Project root: {PROJECT_ROOT}")
    print("=" * 86)

    if not (PROJECT_ROOT / "experiments").is_dir():
        audit.check("Run from project root", False, str(PROJECT_ROOT))
        return audit, {}

    missing = [str(p) for p in required_paths() if not p.is_file()]
    audit.check("All required source and CON output files present", not missing, "; ".join(missing[:8]) if missing else "all files found")
    if missing:
        return audit, {}

    route_manifest = json.loads(ROUTING_MANIFEST.read_text(encoding="utf-8"))
    route_audit = json.loads(ROUTING_AUDIT.read_text(encoding="utf-8"))
    feature_manifest = json.loads(FEATURE_MANIFEST.read_text(encoding="utf-8"))
    feature_audit = json.loads(FEATURE_AUDIT.read_text(encoding="utf-8"))
    audit.check("Routing manifest audited PASS", route_manifest.get("status") == "OUTER_TEST_ROUTING_AUDITED_PASS")
    audit.check("Routing independent audit PASS", route_audit.get("status") == "PASS" and not route_audit.get("problems"))
    audit.check("NLI feature manifest audited PASS", feature_manifest.get("status") == "OUTER_TEST_FEATURES_AUDITED_PASS")
    audit.check("NLI feature independent audit PASS", feature_audit.get("status") == "PASS" and not feature_audit.get("problems"))

    # Read only routing identity/provenance columns; no label-bearing source is loaded.
    routing = pd.read_parquet(ROUTING_PARQUET, columns=[
        "outer_fold", "language", "query_id", "sentence_id", "query_key", "context_group_id",
        "frozen_threshold", "routing_decision", "policy_sha256", "router_sha256",
    ])
    routing["language"] = routing["language"].astype(str).str.upper()
    routing["query_id"] = routing["query_id"].astype(str)
    routing["sentence_id"] = routing["sentence_id"].astype(int)
    routing["outer_fold"] = routing["outer_fold"].astype(int)
    eligible = routing[routing["routing_decision"].astype(str).eq(ROUTE)].copy()
    eligible = eligible.sort_values(["outer_fold", "language", "query_id", "sentence_id"]).reset_index(drop=True)

    expected_rows: dict[tuple[int, str, str, int], dict[str, Any]] = {}
    for row in eligible.to_dict("records"):
        key = make_key(row["outer_fold"], row["language"], row["query_id"], row["sentence_id"])
        if key in expected_rows:
            audit.check("Unique CON routing identities", False, str(key))
        expected_rows[key] = row
    fold_counts = {int(k): int(v) for k, v in eligible.groupby("outer_fold").size().items()}
    audit.check("CON route count is 176", len(eligible) == EXPECTED_ROWS, str(len(eligible)))
    audit.check("CON identity keys are unique", len(expected_rows) == len(eligible))
    audit.check("CON fold distribution", fold_counts == EXPECTED_FOLD_COUNTS, str(fold_counts))

    expected_key_list = [key_list(make_key(r.outer_fold, r.language, r.query_id, r.sentence_id)) for r in eligible.itertuples(index=False)]
    expected_keys_sha256 = sha256_text(json.dumps(expected_key_list, ensure_ascii=False, separators=(",", ":")))
    audit.check("Recomputed expected identity hash", bool(expected_keys_sha256), expected_keys_sha256)
    global EXPECTED_KEYS_SHA256
    EXPECTED_KEYS_SHA256 = expected_keys_sha256

    input_hashes = compute_input_hashes()
    audit.check("Recomputed source input hashes", len(input_hashes) == 13)
    for judge in JUDGES:
        audit_judge(judge, expected_rows, input_hashes, audit)
    audit.flush_aggregates()

    report = {
        "audit_name": "FAJC outer-test CON specialist verifier independent audit v1.0",
        "experiment_id": EXPERIMENT_ID,
        "verifier": VERIFIER,
        "route_required": ROUTE,
        "prompt_version": PROMPT_VERSION,
        "prompt_instruction_sha256": PROMPT_INSTRUCTION_SHA256,
        "schema_version": SCHEMA_VERSION,
        "expected_routed_rows": len(expected_rows),
        "expected_keys_sha256": expected_keys_sha256,
        "routing_manifest_sha256": input_hashes["routing_manifest_sha256"],
        "routing_parquet_sha256": input_hashes["routing_parquet_sha256"],
        "source_input_hashes": input_hashes,
        "fold_distribution": fold_counts,
        "judge_results": audit.judge_results,
        "checks_total": len(audit.checks),
        "checks_passed": sum(1 for c in audit.checks if c["status"] == "PASS"),
        "checks_failed": sum(1 for c in audit.checks if c["status"] == "FAIL"),
        "problems": audit.problems,
        "status": "PASS" if not audit.problems else "FAIL",
        "created_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
    }
    report["checks"] = audit.checks
    return audit, report


def write_report(report: dict[str, Any]) -> tuple[Path, Path]:
    AUDIT_ROOT.mkdir(parents=True, exist_ok=True)
    json_path = AUDIT_ROOT / "con_independent_audit_v1_0.json"
    md_path = AUDIT_ROOT / "con_independent_audit_v1_0.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# FAJC Outer-Test CON Specialist Verifier Independent Audit v1.0",
        "",
        f"**Status:** {report['status']}",
        f"**Checks:** {report['checks_passed']}/{report['checks_total']} passed",
        f"**Expected CON rows:** {report['expected_routed_rows']}",
        f"**Prompt:** `{report['prompt_version']}`",
        f"**Prompt instruction SHA-256:** `{report['prompt_instruction_sha256']}`",
        "",
        "## Judge summaries",
        "",
        "| Judge | Successful | Failure history | Duplicate successful | Missing |",
        "|---|---:|---:|---:|---:|",
    ]
    for judge, data in report["judge_results"].items():
        lines.append(
            f"| {judge} | {data['successful_judgments']} | {data['failure_history_records']} | "
            f"{data['duplicate_successful_records']} | {data['missing_successful_identities']} |"
        )
    lines += ["", "## Failed checks", ""]
    if report["problems"]:
        lines += [f"- {p}" for p in report["problems"]]
    else:
        lines.append("None.")
    lines += ["", "This CON audit does not load gold labels, issue model/API requests, modify verifier outputs, or calculate performance metrics.", ""]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--preflight-only", action="store_true")
    group.add_argument("--run", action="store_true")
    args = parser.parse_args()

    global EXPECTED_KEYS_SHA256
    EXPECTED_KEYS_SHA256 = ""
    audit, report = build_audit(args)
    if args.preflight_only:
        print("\nPREFLIGHT " + ("PASS" if not audit.problems else "FAIL") + ". No files written; no model/API calls.")
        return 0 if not audit.problems else 2

    if not report:
        print("\nAUDIT BLOCKED. No report written because required source files were unavailable.")
        return 2
    json_path, md_path = write_report(report)
    print("\n" + "=" * 86)
    print(f"AUDIT STATUS: {report['status']}")
    print(f"Checks: {report['checks_passed']}/{report['checks_total']} passed; failures: {report['checks_failed']}")
    print(f"JSON report: {json_path}")
    print(f"Markdown report: {md_path}")
    print("CON audit only: no gold labels loaded; no model/API calls; verifier files/manifests unchanged.")
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
