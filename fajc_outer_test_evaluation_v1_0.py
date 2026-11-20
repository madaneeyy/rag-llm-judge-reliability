#!/usr/bin/env python3
"""FAJC-RAG outer-test evaluation v1.0 — offline, read-only scoring.

Compares, separately for each of the three judges, the vanilla baseline with
the complete FAJC-RAG system on the 1,352 held-out MEMERAG-EXT sentence
identities of the five outer folds, following the frozen evaluation contract

    experiments/runs/fajc_rag/outer_test_evaluation_v1_0/evaluation_contract.json

Guarantees
----------
* No provider / model / network calls.
* Every historical artefact is opened read-only; outputs are written only
  inside the evaluation directory, and the contract / architecture files are
  never overwritten.
* Fails closed on missing, duplicate, unexpected or mistyped predictions, on
  audit status other than PASS, and on hash drift of any locked input.
* Deterministic: seeds are fixed by the contract.

Usage (from the project root, .venv active)
-------------------------------------------
    python .\\fajc_outer_test_evaluation_v1_0.py --preflight-only
    python .\\fajc_outer_test_evaluation_v1_0.py --run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
)

# ============================================================================
# 1. Locked paths and constants (must agree with the frozen contract)
# ============================================================================

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "experiments/runs/fajc_rag/outer_test_evaluation_v1_0"
CONTRACT_PATH = OUT / "evaluation_contract.json"
PROTECTED_OUTPUTS = {
    (OUT / "evaluation_contract.json").resolve(),
    (OUT / "evaluation_contract.md").resolve(),
    (OUT / "research_architecture.md").resolve(),
    (OUT / "contract_erratum.md").resolve(),
}

CANONICAL = ROOT / "data/processed/memerag_ext_canonical.parquet"
ASSIGNMENTS = ROOT / "splits/memerag_ext_nested_assignments.parquet"
SPLIT_MANIFEST = ROOT / "splits/memerag_ext_nested_manifest.json"
BASELINE_ROOT = ROOT / "experiments/runs/baseline"
BASELINE_AUDIT_ROOT = ROOT / "reports/baseline"
FAJC = ROOT / "experiments/runs/fajc_rag"
ROUTING_PARQUET = FAJC / "outer_test_routing_v1_2/outer_test_routing.parquet"
ROUTING_MANIFEST = FAJC / "outer_test_routing_v1_2/routing_manifest.json"
ROUTING_AUDIT = FAJC / "outer_test_routing_v1_2/routing_independent_audit.json"
FEATURE_PARQUET = FAJC / "outer_test_nli_features_v1_2/nli_features.parquet"
FEATURE_MANIFEST = FAJC / "outer_test_nli_features_v1_2/nli_feature_manifest.json"
FEATURE_AUDIT = FAJC / "outer_test_nli_features_v1_2/nli_outer_test_independent_audit.json"
VERIFIER_ROOT = FAJC / "outer_test_verifiers_v1_2"
VERIFIER_AUDITS = {
    "ani": FAJC / "outer_test_verifier_audits_v1_2/ani_independent_audit_v1_2.json",
    "con": FAJC / "outer_test_verifier_audits_v1_2/con_independent_audit_v1_0.json",
}
APE_DIRS = [ROOT / "experiments/runs/ape", ROOT / "reports/ape"]

LOCKED_SHA256 = {
    "canonical": "8ff748cee9d31600c4ac003b014c7e36d85d083c8300650c9a1c9b7ca3853ad1",
    "assignments": "a5691dcb56fc793bd6356c27ce766fdbc930456176771f20713e53ae45f39164",
    "routing_parquet": "2c280a21b2c22197e751165832685236c330577a634be7e453fef2076712b916",
}

FOLDS = (0, 1, 2, 3, 4)
EXPECTED_FOLD_ROWS = {0: 274, 1: 277, 2: 271, 3: 261, 4: 269}
EXPECTED_N = 1352
EXPECTED_QUERIES = 750
GOLD_VALUES = ("Supported", "Not Supported")
EXPECTED_GOLD_COUNTS = {"Supported": 986, "Not Supported": 366}
TO_BIN = {"Not Supported": 0, "Supported": 1}
FROZEN_THRESHOLDS = {0: 0.52, 1: 0.34, 2: 0.40, 3: 0.38, 4: 0.36}
EXPECTED_ROUTES = {"ANI": 411, "CON": 176, "NONE": 765}
BASELINE_PROMPT = "baseline-factuality-v1"
SEED = 42

JUDGES: dict[str, dict[str, str]] = {
    "local_qwen3_8b": {"provider": "ollama", "model": "qwen3:8b", "label": "Qwen 3 8B"},
    "gemini_3_5_flash_lite": {"provider": "google_gemini", "model": "gemini-3.5-flash-lite", "label": "Gemini 3.5 Flash Lite"},
    "groq_gpt_oss_120b": {"provider": "groq", "model": "openai/gpt-oss-120b", "label": "Groq GPT-OSS 120B"},
}
VERIFIERS: dict[str, dict[str, Any]] = {
    "ani": {"route": "ANI", "prompt_version": "fajc-ani-v2-development",
            "instruction_sha256": "b63625854a3d58244539689f18c72ecc0c444e6018f25499a999db2f3445462b", "n": 411},
    "con": {"route": "CON", "prompt_version": "fajc-con-v0-development",
            "instruction_sha256": "03136fe8aa89f55676c7758d65b313264f7326f5136c2e6ff421e75c0c1445d3", "n": 176},
}
SCHEMA_VERSION = "fajc-verifier-schema-v1"
FORBIDDEN_GOLD_KEYS = {
    "gold_factuality", "gold_relevance", "gold_fine_grained_factuality", "gold_source",
    "raw_factuality_json", "raw_relevance_json", "raw_fine_grained_factuality_json", "router_target",
}
PRIMARY_STRATA = ("Adds new information", "Contradiction")
CONTROL_STRATA = ("Direct paraphrase", "Logical conclusion")
EXPLORATORY_STRATA = ("Mis-referencing", "Nuance shift", "Wrong reasoning", "Other mistake", "Opinion as fact", "Other")
SYSTEMS = ("vanilla", "fajc")


class IntegrityError(RuntimeError):
    pass


# ============================================================================
# 2. Generic helpers
# ============================================================================

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if not math.isfinite(f) else f
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, Path):
        return str(obj.relative_to(ROOT)) if obj.is_relative_to(ROOT) else str(obj)
    return obj


def guarded_path(path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(OUT.resolve()):
        raise IntegrityError(f"Refusing to write outside the evaluation directory: {path}")
    if resolved in PROTECTED_OUTPUTS:
        raise IntegrityError(f"Refusing to overwrite protected contract/architecture file: {path}")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def write_json(path: Path, obj: Any) -> None:
    p = guarded_path(path)
    p.write_text(json.dumps(to_jsonable(obj), indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    guarded_path(path).write_text(text, encoding="utf-8")


def write_csv(path: Path, df: pd.DataFrame) -> None:
    df.to_csv(guarded_path(path), index=False, float_format="%.6f")


def git_head() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


class Checks:
    """Ordered integrity-check ledger; any failure blocks scoring."""

    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []
        self.warnings: list[dict[str, Any]] = []

    def check(self, name: str, ok: bool, detail: Any = None) -> bool:
        self.items.append({"check": name, "passed": bool(ok), "detail": detail})
        return bool(ok)

    def warn(self, name: str, detail: Any) -> None:
        self.warnings.append({"warning": name, "detail": detail})

    @property
    def failed(self) -> list[dict[str, Any]]:
        return [c for c in self.items if not c["passed"]]

    @property
    def status(self) -> str:
        return "PASS" if not self.failed else "FAIL"


# ============================================================================
# 3. Contract
# ============================================================================

def load_contract(ck: Checks) -> dict[str, Any]:
    if not CONTRACT_PATH.is_file():
        raise IntegrityError(f"Evaluation contract missing: {CONTRACT_PATH}")
    c = read_json(CONTRACT_PATH)
    ck.check("contract: status FROZEN", c.get("status") == "FROZEN", c.get("status"))
    ck.check("contract: composition rule REPLACE_V1", c["9_final_fajc_prediction"]["rule_id"] == "REPLACE_V1")
    ck.check("contract: canonical hash agrees", c["1_dataset_and_gold"]["canonical_sha256"] == LOCKED_SHA256["canonical"])
    ck.check("contract: assignments hash agrees", c["4_folds"]["assignments_sha256"] == LOCKED_SHA256["assignments"])
    ck.check("contract: routing hash agrees", c["8_routing_source"]["sha256"] == LOCKED_SHA256["routing_parquet"])
    ck.check("contract: thresholds agree", {int(k): v for k, v in c["8_routing_source"]["frozen_thresholds"].items()} == FROZEN_THRESHOLDS)
    ck.check("contract: ANI prompt agrees", c["6_ani_source"]["prompt_instruction_sha256"] == VERIFIERS["ani"]["instruction_sha256"])
    ck.check("contract: CON prompt agrees", c["7_con_source"]["prompt_instruction_sha256"] == VERIFIERS["con"]["instruction_sha256"])
    ci, pt = c["14_confidence_intervals"], c["15_paired_tests"]
    ck.check("contract: CI parameters", ci["cluster_unit"].startswith("query_key") and ci["replicates"] >= 1000 and ci["seed"] == SEED, ci)
    ck.check("contract: permutation parameters", pt["permutations"] >= 1000, pt["permutations"])
    if ck.failed:
        raise IntegrityError(f"Contract checks failed: {ck.failed}")
    return c


# ============================================================================
# 4. Loading and validation
# ============================================================================

def load_population(ck: Checks) -> pd.DataFrame:
    for name, path in (("canonical", CANONICAL), ("assignments", ASSIGNMENTS), ("routing_parquet", ROUTING_PARQUET)):
        ck.check(f"hash locked: {name}", sha256_file(path) == LOCKED_SHA256[name], str(path.relative_to(ROOT)))

    canon = pd.read_parquet(CANONICAL, columns=["language", "query_id", "sentence_id", "gold_factuality", "gold_fine_grained_factuality"])
    ck.check("canonical: 1,352 rows", len(canon) == EXPECTED_N, len(canon))
    ck.check("canonical: sentence_id integer dtype", pd.api.types.is_integer_dtype(canon["sentence_id"]), str(canon["sentence_id"].dtype))
    ck.check("canonical: query_id values are str", canon["query_id"].map(lambda v: isinstance(v, str)).all())
    canon["language"] = canon["language"].astype(str).str.strip().str.upper()
    canon["sentence_id"] = canon["sentence_id"].astype(np.int64)
    ck.check("canonical: identities unique", not canon.duplicated(["language", "query_id", "sentence_id"]).any())
    gold_counts = canon["gold_factuality"].value_counts().to_dict()
    ck.check("canonical: gold values/counts as locked", gold_counts == EXPECTED_GOLD_COUNTS, gold_counts)
    ck.check("canonical: no missing fine-grained category", canon["gold_fine_grained_factuality"].notna().all())

    assign = pd.read_parquet(ASSIGNMENTS, columns=["language", "query_id", "query_key", "context_group_id", "outer_fold"])
    assign["language"] = assign["language"].astype(str).str.strip().str.upper()
    ck.check("split: 750 unique queries", len(assign) == EXPECTED_QUERIES and not assign.duplicated(["language", "query_id"]).any())
    ck.check("split manifest: PASS", read_json(SPLIT_MANIFEST).get("status") == "PASS")
    pop = canon.merge(assign, on=["language", "query_id"], how="left", validate="many_to_one")
    ck.check("split join: every sentence has a fold", pop["outer_fold"].notna().all())
    pop["outer_fold"] = pop["outer_fold"].astype(np.int64)
    ck.check("split join: query_key == language::query_id", (pop["query_key"] == pop["language"] + "::" + pop["query_id"]).all())
    fold_rows = pop.groupby("outer_fold").size().to_dict()
    ck.check("split join: rows per fold", fold_rows == EXPECTED_FOLD_ROWS, fold_rows)
    ck.check("split: context groups never span folds", (pop.groupby("context_group_id")["outer_fold"].nunique() == 1).all())

    rt = pd.read_parquet(ROUTING_PARQUET)
    rt["language"] = rt["language"].astype(str).str.strip().str.upper()
    rt["query_id"] = rt["query_id"].astype(str)
    ck.check("routing: sentence_id integer dtype", pd.api.types.is_integer_dtype(rt["sentence_id"]), str(rt["sentence_id"].dtype))
    rt["sentence_id"] = rt["sentence_id"].astype(np.int64)
    ck.check("routing: identities unique", not rt.duplicated(["language", "query_id", "sentence_id"]).any())
    pop = pop.merge(
        rt[["language", "query_id", "sentence_id", "outer_fold", "context_group_id", "routing_decision", "frozen_threshold",
            "p_ani", "p_con", "max_special_probability", "policy_sha256", "router_sha256"]],
        on=["language", "query_id", "sentence_id"], how="outer", validate="one_to_one", indicator=True, suffixes=("", "_route"))
    ck.check("routing join: exact identity match (no left/right only)", (pop["_merge"] == "both").all(), pop["_merge"].value_counts().to_dict())
    pop = pop.drop(columns="_merge")
    ck.check("routing: fold equals split fold", (pop["outer_fold"] == pop["outer_fold_route"].astype(np.int64)).all())
    ck.check("routing: context group equals split", (pop["context_group_id"].astype(np.int64) == pop["context_group_id_route"].astype(np.int64)).all())
    pop = pop.drop(columns=["outer_fold_route", "context_group_id_route"])
    ck.check("routing: decisions in {ANI,CON,NONE}", set(pop["routing_decision"]) <= set(EXPECTED_ROUTES))
    rc = pop["routing_decision"].value_counts().to_dict()
    ck.check("routing: route counts 411/176/765", rc == EXPECTED_ROUTES, rc)
    ck.check("routing: thresholds equal frozen thresholds",
             np.allclose(pop["frozen_threshold"].to_numpy(float), pop["outer_fold"].map(FROZEN_THRESHOLDS).to_numpy(float)))
    special = np.maximum(pop["p_ani"], pop["p_con"])
    recomputed = np.where(special >= pop["frozen_threshold"], np.where(pop["p_ani"] >= pop["p_con"], "ANI", "CON"), "NONE")
    ck.check("routing: rule recomputed from stored probabilities", (recomputed == pop["routing_decision"].to_numpy()).all(),
             int((recomputed != pop["routing_decision"].to_numpy()).sum()))
    pop["gold_bin"] = pop["gold_factuality"].map(TO_BIN).astype(np.int8)
    return pop.sort_values(["outer_fold", "language", "query_id", "sentence_id"]).reset_index(drop=True)


def check_audits(ck: Checks) -> dict[str, Any]:
    out: dict[str, Any] = {}
    rman, raud = read_json(ROUTING_MANIFEST), read_json(ROUTING_AUDIT)
    ck.check("routing manifest: OUTER_TEST_ROUTING_AUDITED_PASS", rman.get("status") == "OUTER_TEST_ROUTING_AUDITED_PASS", rman.get("status"))
    ck.check("routing manifest: output hash equals parquet", rman.get("output_file_sha256") == LOCKED_SHA256["routing_parquet"])
    ck.check("routing manifest: gold not loaded / not used",
             rman.get("gold_label_columns_loaded") is False and rman.get("gold_labels_used_for_routing") is False)
    ck.check("routing audit: PASS with no problems", raud.get("status") == "PASS" and not raud.get("problems"), raud.get("status"))
    ck.check("routing audit: audited parquet hash equals current", raud.get("routing_parquet_sha256") == LOCKED_SHA256["routing_parquet"])
    fman, faud = read_json(FEATURE_MANIFEST), read_json(FEATURE_AUDIT)
    ck.check("NLI feature manifest: audited PASS", fman.get("status") == "OUTER_TEST_FEATURES_AUDITED_PASS", fman.get("status"))
    ck.check("NLI feature audit: PASS, 0 failed, no problems",
             faud.get("status") == "PASS" and faud.get("checks_failed") == 0 and not faud.get("problems"))
    ck.check("NLI features: parquet hash equals routing provenance", sha256_file(FEATURE_PARQUET) == rman.get("source_feature_sha256"))
    out["routing"] = {"status": raud.get("status"), "checks_passed": raud.get("checks_passed"), "problems": raud.get("problems")}
    out["nli_features"] = {"status": faud.get("status"), "checks_passed": faud.get("checks_passed"), "checks_failed": faud.get("checks_failed")}
    out["nli_feature_extraction_runtime"] = {"elapsed_seconds": fman.get("elapsed_seconds"), "device": fman.get("device")}

    for v, path in VERIFIER_AUDITS.items():
        a = read_json(path)
        spec = VERIFIERS[v]
        ok = a.get("status") == "PASS" and a.get("checks_failed") == 0 and not a.get("problems")
        ck.check(f"{v.upper()} audit: PASS, 0 failed, no problems", ok, {"passed": a.get("checks_passed"), "failed": a.get("checks_failed")})
        ck.check(f"{v.upper()} audit: prompt version and instruction hash", a.get("prompt_version") == spec["prompt_version"]
                 and a.get("prompt_instruction_sha256") == spec["instruction_sha256"])
        ck.check(f"{v.upper()} audit: routing parquet hash equals current", a.get("routing_parquet_sha256") == LOCKED_SHA256["routing_parquet"])
        for j in JUDGES:
            jr = a.get("judge_results", {}).get(j, {})
            jsonl = VERIFIER_ROOT / j / f"{v}.jsonl"
            ck.check(f"{v.upper()} {j}: JSONL byte-identical to audited file", jr.get("jsonl_sha256") == sha256_file(jsonl))
        out[f"{v}_audit"] = {"status": a.get("status"), "checks_passed": a.get("checks_passed"),
                             "checks_failed": a.get("checks_failed"), "problems": a.get("problems")}

    # Baseline audits: informational (records are independently re-validated below).
    base_audits: dict[str, Any] = {}
    for j in JUDGES:
        for k in FOLDS:
            cand = [BASELINE_AUDIT_ROOT / f"{j}_outer_fold_{k}_independent_audit.json",
                    BASELINE_ROOT / j / f"outer_fold_{k}_independent_audit.json",
                    BASELINE_ROOT / j / f"outer_fold_{k}_hash_forensic_audit.json"]
            found = {p.name: read_json(p) for p in cand if p.is_file()}
            jsonl_hash = sha256_file(BASELINE_ROOT / j / f"outer_fold_{k}.jsonl")
            entry = {name: {"status": a.get("status"),
                            "jsonl_sha256_matches_current": (a.get("jsonl_sha256") == jsonl_hash) if a.get("jsonl_sha256") else None}
                     for name, a in found.items()}
            base_audits[f"{j}/fold_{k}"] = entry
            if not any(e["status"] == "PASS" for e in entry.values()):
                ck.warn("baseline: no PASS independent audit file in repository", f"{j} fold {k}")
            for name, e in entry.items():
                if e["jsonl_sha256_matches_current"] is False:
                    ck.check(f"baseline audit {name}: audited JSONL hash equals current", False, f"{j} fold {k}")
    out["baseline_audits"] = base_audits
    return out


def scan_gold_keys(rec: dict[str, Any]) -> set[str]:
    keys = set(rec)
    if isinstance(rec.get("input"), dict):
        keys |= set(rec["input"])
    return keys & FORBIDDEN_GOLD_KEYS


def load_baseline(ck: Checks, judge: str, pop: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    spec = JUDGES[judge]
    rows: list[dict[str, Any]] = []
    counts = {"success": 0, "baseline_failure": 0, "baseline_run_event": 0}
    errors: list[str] = []
    for k in FOLDS:
        path = BASELINE_ROOT / judge / f"outer_fold_{k}.jsonl"
        with path.open("r", encoding="utf-8") as f:
            for ln, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError as exc:
                    errors.append(f"{path.name}:{ln} malformed JSON {exc}")
                    continue
                rt = r.get("record_type")
                if rt in ("baseline_failure", "baseline_run_event"):
                    counts[rt] += 1
                    continue
                if rt != "baseline_judgment":
                    errors.append(f"{path.name}:{ln} unknown record_type {rt!r}")
                    continue
                if judge == "local_qwen3_8b" and r.get("status") != "success":
                    errors.append(f"{path.name}:{ln} Qwen judgment without status=success")
                    continue
                bad = scan_gold_keys(r)
                if bad:
                    errors.append(f"{path.name}:{ln} gold keys present {sorted(bad)}")
                for fld, exp in (("judge_id", judge), ("provider", spec["provider"]), ("model", spec["model"]),
                                 ("prompt_version", BASELINE_PROMPT), ("seed", SEED), ("outer_fold", k)):
                    if r.get(fld) != exp:
                        errors.append(f"{path.name}:{ln} {fld}={r.get(fld)!r} expected {exp!r}")
                if not (is_int(r.get("sentence_id")) and isinstance(r.get("query_id"), str) and is_int(r.get("outer_fold"))):
                    errors.append(f"{path.name}:{ln} identity field types invalid")
                    continue
                if r.get("verdict") not in GOLD_VALUES:
                    errors.append(f"{path.name}:{ln} invalid verdict {r.get('verdict')!r}")
                    continue
                counts["success"] += 1
                rows.append({"outer_fold": int(r["outer_fold"]), "language": str(r["language"]).strip().upper(),
                             "query_id": r["query_id"], "sentence_id": int(r["sentence_id"]), "verdict": r["verdict"],
                             "latency_seconds": r.get("request_latency_seconds"), "attempts_used": r.get("attempts_used"),
                             "usage": r.get("usage") or {}, "expected_api_cost_usd": r.get("expected_api_cost_usd")})
    ck.check(f"baseline {judge}: all records parse and validate", not errors, errors[:20])
    df = pd.DataFrame(rows)
    key = ["outer_fold", "language", "query_id", "sentence_id"]
    dups = int(df.duplicated(key).sum())
    ck.check(f"baseline {judge}: no duplicate successful predictions", dups == 0, dups)
    exp = set(map(tuple, pop[key].itertuples(index=False, name=None)))
    got = set(map(tuple, df[key].itertuples(index=False, name=None)))
    ck.check(f"baseline {judge}: no missing keys", not (exp - got), sorted(exp - got)[:20])
    ck.check(f"baseline {judge}: no unexpected keys", not (got - exp), sorted(got - exp)[:20])
    ck.check(f"baseline {judge}: 1,352 successes", counts["success"] == EXPECTED_N, counts)
    return df, counts


def load_specialist(ck: Checks, judge: str, v: str, pop: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    spec, vs = JUDGES[judge], VERIFIERS[v]
    path = VERIFIER_ROOT / judge / f"{v}.jsonl"
    man = read_json(VERIFIER_ROOT / judge / f"{v}_manifest.json")
    tag = f"{v.upper()} {judge}"
    ck.check(f"{tag} manifest: prompt/instruction/model", man.get("prompt_version") == vs["prompt_version"]
             and man.get("prompt_instruction_sha256") == vs["instruction_sha256"] and man.get("model") == spec["model"]
             and man.get("provider") == spec["provider"] and man.get("schema_version") == SCHEMA_VERSION)
    ck.check(f"{tag} manifest: {vs['n']} expected and successful, 0 remaining",
             man.get("expected_routed_rows") == vs["n"] and man.get("successful_judgments") == vs["n"] and man.get("remaining_judgments") == 0)
    ck.check(f"{tag} manifest: label embargo affirmed", man.get("gold_labels_sent_to_provider") is False
             and man.get("outer_test_labels_or_predictions_sent_to_provider") is False)
    routing = pop.set_index(["outer_fold", "language", "query_id", "sentence_id"])
    rows: list[dict[str, Any]] = []
    counts = {"success": 0, "failure": 0, "failure_error_types": {}}
    errors: list[str] = []
    with path.open("r", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"{ln}: malformed JSON {exc}")
                continue
            rt, st = r.get("record_type"), r.get("status")
            if rt == "fajc_outer_test_verifier_failure" and st == "failure":
                counts["failure"] += 1
                et = str(r.get("error_type"))
                counts["failure_error_types"][et] = counts["failure_error_types"].get(et, 0) + 1
                continue
            if not (rt == "fajc_outer_test_verifier_judgment" and st == "success"):
                errors.append(f"{ln}: unknown record_type/status {rt!r}/{st!r}")
                continue
            bad = scan_gold_keys(r)
            if bad:
                errors.append(f"{ln}: gold keys present {sorted(bad)}")
            for fld, exp in (("judge_id", judge), ("verifier", v), ("provider", spec["provider"]), ("model", spec["model"]),
                             ("prompt_version", vs["prompt_version"]), ("schema_version", SCHEMA_VERSION), ("seed", SEED),
                             ("temperature", 0), ("routing_decision", vs["route"]), ("gold_labels_sent_to_provider", False)):
                if r.get(fld) != exp:
                    errors.append(f"{ln}: {fld}={r.get(fld)!r} expected {exp!r}")
            if not (is_int(r.get("sentence_id")) and isinstance(r.get("query_id"), str) and is_int(r.get("outer_evaluation_fold"))):
                errors.append(f"{ln}: identity field types invalid")
                continue
            if r.get("verdict") not in GOLD_VALUES:
                errors.append(f"{ln}: invalid verdict {r.get('verdict')!r}")
                continue
            key = (int(r["outer_evaluation_fold"]), str(r["language"]).strip().upper(), r["query_id"], int(r["sentence_id"]))
            if key in routing.index:
                rr = routing.loc[key]
                if rr["routing_decision"] != vs["route"]:
                    errors.append(f"{ln}: key {key} is routed {rr['routing_decision']} in routing parquet")
                if not math.isclose(float(r.get("frozen_threshold")), float(rr["frozen_threshold"])) \
                        or r.get("policy_sha256") != rr["policy_sha256"] or r.get("router_sha256") != rr["router_sha256"]:
                    errors.append(f"{ln}: threshold/policy/router provenance differs from routing parquet for {key}")
                if r.get("query_key") != rr["query_key"]:
                    errors.append(f"{ln}: query_key mismatch for {key}")
            counts["success"] += 1
            rows.append({"outer_fold": key[0], "language": key[1], "query_id": key[2], "sentence_id": key[3],
                         "verdict": r["verdict"], "latency_seconds": r.get("latency_seconds"),
                         "attempts_used": r.get("attempts_used"), "usage": r.get("usage") or {}})
    ck.check(f"{tag}: all records parse and validate", not errors, errors[:20])
    df = pd.DataFrame(rows)
    kcols = ["outer_fold", "language", "query_id", "sentence_id"]
    dups = int(df.duplicated(kcols).sum())
    ck.check(f"{tag}: no duplicate successful predictions", dups == 0, dups)
    routed = pop.loc[pop["routing_decision"] == vs["route"], kcols]
    exp = set(map(tuple, routed.itertuples(index=False, name=None)))
    got = set(map(tuple, df[kcols].itertuples(index=False, name=None)))
    ck.check(f"{tag}: every routed key has a prediction", not (exp - got), sorted(exp - got)[:20])
    ck.check(f"{tag}: no prediction outside the routed set", not (got - exp), sorted(got - exp)[:20])
    ck.check(f"{tag}: {vs['n']} successes", counts["success"] == vs["n"], counts)
    return df, counts


def build_identity_table(ck: Checks, pop: pd.DataFrame, base: dict[str, pd.DataFrame],
                         spec: dict[tuple[str, str], pd.DataFrame]) -> pd.DataFrame:
    key = ["outer_fold", "language", "query_id", "sentence_id"]
    frames = []
    for j in JUDGES:
        t = pop.merge(base[j][key + ["verdict"]].rename(columns={"verdict": "vanilla_verdict"}),
                      on=key, how="left", validate="one_to_one")
        s = pd.concat([spec[(j, "ani")][key + ["verdict"]], spec[(j, "con")][key + ["verdict"]]], ignore_index=True)
        ck.check(f"identity {j}: ANI and CON keys disjoint", not s.duplicated(key).any())
        t = t.merge(s.rename(columns={"verdict": "specialist_verdict"}), on=key, how="left", validate="one_to_one")
        routed = t["routing_decision"].isin(["ANI", "CON"])
        ck.check(f"identity {j}: vanilla verdict present for all rows", t["vanilla_verdict"].notna().all())
        ck.check(f"identity {j}: specialist verdict present iff routed",
                 (t["specialist_verdict"].notna() == routed).all())
        # REPLACE_V1 composition (contract section 9).
        t["fajc_verdict"] = np.where(routed, t["specialist_verdict"], t["vanilla_verdict"])
        t["fajc_source"] = np.where(t["routing_decision"] == "ANI", "ani_specialist",
                                    np.where(t["routing_decision"] == "CON", "con_specialist", "vanilla_baseline"))
        ck.check(f"identity {j}: FAJC verdict constructible for all rows", t["fajc_verdict"].isin(GOLD_VALUES).all())
        ck.check(f"identity {j}: NONE rows equal vanilla", (t.loc[~routed, "fajc_verdict"] == t.loc[~routed, "vanilla_verdict"]).all())
        ck.check(f"identity {j}: 1,352 rows", len(t) == EXPECTED_N, len(t))
        t.insert(0, "judge_id", j)
        frames.append(t)
    ident = pd.concat(frames, ignore_index=True)
    ident["vanilla_bin"] = ident["vanilla_verdict"].map(TO_BIN).astype(np.int8)
    ident["fajc_bin"] = ident["fajc_verdict"].map(TO_BIN).astype(np.int8)
    ck.check("identity: judge x key unique", not ident.duplicated(["judge_id"] + key).any())
    return ident


def self_tests(ck: Checks) -> None:
    """Verify metric and bootstrap arithmetic on synthetic clustered data."""
    rng = np.random.default_rng(0)
    n_cl = 40
    sizes = rng.integers(1, 9, size=n_cl)
    cl = np.repeat(np.arange(n_cl), sizes)
    g = rng.integers(0, 2, size=cl.size).astype(np.int8)
    v = np.where(rng.random(cl.size) < 0.8, g, 1 - g).astype(np.int8)
    f = np.where(rng.random(cl.size) < 0.85, g, 1 - g).astype(np.int8)
    m = metrics_from_counts(counts4(g, f)[None, :])
    ck.check("selftest: BA matches sklearn", math.isclose(m["balanced_accuracy"][0], balanced_accuracy_score(g, f)))
    ck.check("selftest: kappa matches sklearn", math.isclose(m["cohen_kappa"][0], cohen_kappa_score(g, f)))
    ck.check("selftest: macro-F1 matches sklearn", math.isclose(m["macro_f1"][0], f1_score(g, f, average="macro")))
    cells = cluster_cells(cl, n_cl, g, v, f)
    ones = np.ones((1, n_cl))
    vb, fb = system_counts(ones @ cells)
    d = metrics_from_counts(fb)["accuracy"][0] - metrics_from_counts(vb)["accuracy"][0]
    ck.check("selftest: identity resample reproduces Δaccuracy with unequal clusters (scripts/27 defect guard)",
             math.isclose(d, float(np.mean(f == g) - np.mean(v == g))))
    sw = swap_cells(cells)
    vs_, fs_ = system_counts(ones @ sw)
    ck.check("selftest: full swap exchanges systems", np.array_equal(vs_, fb) and np.array_equal(fs_, vb))


# ============================================================================
# 5. Metric arithmetic (vectorised over replicates)
# ============================================================================

def counts4(gold: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """[n00, n01, n10, n11] with index gold*2+pred; 1 = Supported."""
    return np.bincount(gold.astype(np.int64) * 2 + pred.astype(np.int64), minlength=4).astype(np.float64)


def _div(a: np.ndarray, b: np.ndarray, zero: float) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b > 0, a / np.where(b > 0, b, 1.0), zero)


def metrics_from_counts(c: np.ndarray) -> dict[str, np.ndarray]:
    """c[..., 4] = n00 (gold NS, pred NS), n01 (gold NS, pred S), n10 (gold S, pred NS), n11."""
    n00, n01, n10, n11 = (c[..., i] for i in range(4))
    n = n00 + n01 + n10 + n11
    rec_s = _div(n11, n11 + n10, np.nan)
    rec_ns = _div(n00, n00 + n01, np.nan)
    prec_s = _div(n11, n11 + n01, 0.0)       # zero_division=0, as scripts/27
    prec_ns = _div(n00, n00 + n10, 0.0)
    f1_s = _div(2 * prec_s * rec_s, prec_s + rec_s, 0.0)
    f1_ns = _div(2 * prec_ns * rec_ns, prec_ns + rec_ns, 0.0)
    po = _div(n00 + n11, n, np.nan)
    pe = _div((n11 + n10) * (n11 + n01) + (n00 + n01) * (n00 + n10), n * n, np.nan)
    kappa = _div(po - pe, 1 - pe, np.nan)
    return {
        "n": n, "accuracy": po, "balanced_accuracy": (rec_s + rec_ns) / 2, "cohen_kappa": kappa,
        "macro_precision": (prec_s + prec_ns) / 2, "macro_recall": (rec_s + rec_ns) / 2, "macro_f1": (f1_s + f1_ns) / 2,
        "supported_precision": prec_s, "supported_recall": rec_s, "supported_f1": f1_s,
        "not_supported_precision": prec_ns, "not_supported_recall": rec_ns, "not_supported_f1": f1_ns,
        "support_supported": n11 + n10, "support_not_supported": n00 + n01,
        "tn_gold_ns_pred_ns": n00, "fp_gold_ns_pred_s": n01, "fn_gold_s_pred_ns": n10, "tp_gold_s_pred_s": n11,
    }


METRIC_KEYS = ["accuracy", "balanced_accuracy", "cohen_kappa", "macro_precision", "macro_recall", "macro_f1",
               "supported_precision", "supported_recall", "supported_f1",
               "not_supported_precision", "not_supported_recall", "not_supported_f1"]
DELTA_KEYS = ["balanced_accuracy", "cohen_kappa", "accuracy", "macro_f1", "not_supported_recall", "supported_recall"]


def cluster_cells(codes: np.ndarray, n_clusters: int, g: np.ndarray, v: np.ndarray, f: np.ndarray) -> np.ndarray:
    """(n_clusters, 8) counts of cell g*4 + v*2 + f."""
    cell = g.astype(np.int64) * 4 + v.astype(np.int64) * 2 + f.astype(np.int64)
    return np.bincount(codes * 8 + cell, minlength=n_clusters * 8).reshape(n_clusters, 8).astype(np.float64)


def system_counts(cells: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = cells.reshape(*cells.shape[:-1], 2, 2, 2)  # g, v, f
    return c.sum(axis=-1).reshape(*cells.shape[:-1], 4), c.sum(axis=-2).reshape(*cells.shape[:-1], 4)


def swap_cells(cells: np.ndarray) -> np.ndarray:
    c = cells.reshape(*cells.shape[:-1], 2, 2, 2)
    return np.swapaxes(c, -1, -2).reshape(cells.shape)


def stratified_multiplicities(codes_fold: np.ndarray, reps: int, seed: int) -> np.ndarray:
    """(reps, n_clusters) bootstrap multiplicities; clusters resampled within their outer fold."""
    rng = np.random.default_rng(seed)
    n = codes_fold.size
    m = np.zeros((reps, n), dtype=np.float32)
    rows = np.arange(reps)[:, None]
    for k in FOLDS:
        members = np.flatnonzero(codes_fold == k)
        draw = members[rng.integers(0, members.size, size=(reps, members.size))]
        np.add.at(m, (np.broadcast_to(rows, draw.shape), draw), 1.0)
    return m


def pct_ci(x: np.ndarray, alpha: float = 0.05) -> list[float | None]:
    x = x[np.isfinite(x)]
    if x.size == 0:
        return [None, None]
    return [float(np.percentile(x, 100 * alpha / 2)), float(np.percentile(x, 100 * (1 - alpha / 2)))]


def holm(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, running, out = len(items), 0.0, {}
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


# ============================================================================
# 6. Analysis
# ============================================================================

class Clusters:
    def __init__(self, pop: pd.DataFrame, col: str) -> None:
        cl = pop[[col, "outer_fold"]].drop_duplicates().sort_values([ "outer_fold", col]).reset_index(drop=True)
        if cl[col].duplicated().any():
            raise IntegrityError(f"Cluster unit {col} spans folds; stratified bootstrap invalid")
        self.col = col
        self.index = {c: i for i, c in enumerate(cl[col])}
        self.fold = cl["outer_fold"].to_numpy()
        self.n = len(cl)

    def codes(self, df: pd.DataFrame) -> np.ndarray:
        return df[self.col].map(self.index).to_numpy(np.int64)


def cells_for(df: pd.DataFrame, clusters: Clusters) -> np.ndarray:
    return cluster_cells(clusters.codes(df), clusters.n, df["gold_bin"].to_numpy(), df["vanilla_bin"].to_numpy(),
                         df["fajc_bin"].to_numpy())


def summarise(cells: np.ndarray, mult: np.ndarray | None) -> dict[str, Any]:
    """Point estimates for both systems and Δ, with bootstrap CIs when mult is supplied."""
    vc, fc = system_counts(cells.sum(axis=0))
    mv, mf = metrics_from_counts(vc), metrics_from_counts(fc)
    out: dict[str, Any] = {"n": int(vc.sum()), "vanilla": {k: float(mv[k]) for k in mv}, "fajc": {k: float(mf[k]) for k in mf}}
    out["delta_fajc_minus_vanilla"] = {k: float(mf[k] - mv[k]) for k in METRIC_KEYS}
    if mult is not None:
        bv, bf = system_counts(mult @ cells)
        Bv, Bf = metrics_from_counts(bv), metrics_from_counts(bf)
        out["ci95"] = {"vanilla": {k: pct_ci(Bv[k]) for k in METRIC_KEYS}, "fajc": {k: pct_ci(Bf[k]) for k in METRIC_KEYS},
                       "delta_fajc_minus_vanilla": {k: pct_ci(Bf[k] - Bv[k]) for k in METRIC_KEYS}}
    return out


def permutation_test(cells: np.ndarray, signs: np.ndarray) -> dict[str, Any]:
    base = cells.sum(axis=0)
    diff = swap_cells(cells) - cells
    tot = base[None, :] + signs @ diff
    pv, pf = system_counts(tot)
    Mv, Mf = metrics_from_counts(pv), metrics_from_counts(pf)
    vc, fc = system_counts(base)
    ov, of = metrics_from_counts(vc), metrics_from_counts(fc)
    res = {}
    for k in ("balanced_accuracy", "cohen_kappa", "accuracy", "macro_f1"):
        obs = float(of[k] - ov[k])
        null = Mf[k] - Mv[k]
        exceed = int(np.sum(np.abs(null) >= abs(obs) - 1e-12))
        res[k] = {"observed_delta": obs, "p_two_sided": (1 + exceed) / (1 + null.size), "permutations": int(null.size),
                  "null_sd": float(np.std(null))}
    return res


def mcnemar_tests(df: pd.DataFrame, clusters: Clusters) -> dict[str, Any]:
    vc = (df["vanilla_bin"] == df["gold_bin"]).to_numpy()
    fc = (df["fajc_bin"] == df["gold_bin"]).to_numpy()
    b, c = int(np.sum(vc & ~fc)), int(np.sum(~vc & fc))
    exact = stats.binomtest(min(b, c), b + c, 0.5).pvalue if b + c > 0 else 1.0
    codes = clusters.codes(df)
    bk = np.bincount(codes, weights=(vc & ~fc).astype(float), minlength=clusters.n)
    ck_ = np.bincount(codes, weights=(~vc & fc).astype(float), minlength=clusters.n)
    den = float(np.sum((bk - ck_) ** 2))
    x2 = (bk.sum() - ck_.sum()) ** 2 / den if den > 0 else float("nan")
    return {
        "discordant_vanilla_correct_fajc_wrong": b, "discordant_vanilla_wrong_fajc_correct": c,
        "exact_mcnemar_sentence_level": {"p_two_sided": float(exact), "role": "diagnostic only; assumes independent sentences (violated)"},
        "clustered_mcnemar_durkalski_2003": {"chi2_df1": x2, "p_value": float(stats.chi2.sf(x2, 1)) if math.isfinite(x2) else None,
                                             "clusters": clusters.n, "role": "secondary test for Δaccuracy"},
    }


def transitions(df: pd.DataFrame) -> dict[str, int]:
    vc = df["vanilla_bin"] == df["gold_bin"]
    fc = df["fajc_bin"] == df["gold_bin"]
    vs, fs = df["vanilla_verdict"], df["fajc_verdict"]
    return {
        "n": int(len(df)), "verdict_unchanged": int((vs == fs).sum()),
        "changed_supported_to_not_supported": int(((vs == "Supported") & (fs == "Not Supported")).sum()),
        "changed_not_supported_to_supported": int(((vs == "Not Supported") & (fs == "Supported")).sum()),
        "both_correct": int((vc & fc).sum()), "both_wrong": int((~vc & ~fc).sum()),
        "correct_to_incorrect": int((vc & ~fc).sum()), "incorrect_to_correct": int((~vc & fc).sum()),
        "net_corrected": int((~vc & fc).sum() - (vc & ~fc).sum()),
    }


def router_target(cat: pd.Series) -> pd.Series:
    return np.where(cat == "Adds new information", "ANI", np.where(cat == "Contradiction", "CON", "NONE"))


def failure_strata(df: pd.DataFrame, clusters: Clusters, mult: np.ndarray) -> list[dict[str, Any]]:
    rows = []
    for cat in PRIMARY_STRATA + CONTROL_STRATA + EXPLORATORY_STRATA:
        sub = df[df["gold_fine_grained_factuality"] == cat]
        if sub.empty:
            continue
        codes = clusters.codes(sub)
        vs = np.bincount(codes, weights=(sub["vanilla_bin"] == 1).to_numpy(float), minlength=clusters.n)
        fs = np.bincount(codes, weights=(sub["fajc_bin"] == 1).to_numpy(float), minlength=clusters.n)
        nn = np.bincount(codes, minlength=clusters.n).astype(float)
        bn = mult @ nn
        with np.errstate(invalid="ignore", divide="ignore"):
            bv, bf = (mult @ vs) / bn, (mult @ fs) / bn
        role = "primary_failure" if cat in PRIMARY_STRATA else ("supported_control" if cat in CONTROL_STRATA else "exploratory")
        rows.append({
            "category": cat, "role": role, "n": int(len(sub)),
            "gold_supported_share": float((sub["gold_bin"] == 1).mean()),
            "routed_ani": int((sub["routing_decision"] == "ANI").sum()), "routed_con": int((sub["routing_decision"] == "CON").sum()),
            "vanilla_p_pred_supported": float(vs.sum() / nn.sum()), "fajc_p_pred_supported": float(fs.sum() / nn.sum()),
            "delta_p_pred_supported": float((fs.sum() - vs.sum()) / nn.sum()),
            "delta_ci95": pct_ci(bf - bv),
            "interpretation": ("miss rate (lower is better)" if role == "primary_failure"
                               else "1 - false rejection (higher is better)" if role == "supported_control"
                               else "P(pred Supported); compare with gold_supported_share"),
        })
    return rows


def cost_block(records: list[dict[str, Any]], kind: str, judge: str) -> dict[str, Any]:
    lat = np.array([r["latency_seconds"] for r in records if isinstance(r.get("latency_seconds"), (int, float))], float)
    att = [r["attempts_used"] for r in records if is_int(r.get("attempts_used"))]
    u = [r["usage"] for r in records]

    def tot(keys: tuple[str, ...]) -> dict[str, Any]:
        vals = [sum(x[k] for k in keys) for x in u if all(isinstance(x.get(k), (int, float)) for k in keys)]
        return {"total": float(sum(vals)) if vals else None, "records_with_field": len(vals), "records": len(u)}

    if judge == "local_qwen3_8b":
        inp, outp, total = ("prompt_eval_count",), ("eval_count",), ("prompt_eval_count", "eval_count")
    elif judge == "groq_gpt_oss_120b":
        inp, outp, total = ("prompt_tokens",), ("completion_tokens",), ("total_tokens",)
    elif kind == "specialist":
        inp, outp, total = ("total_input_tokens",), ("total_output_tokens",), ("total_tokens",)
    else:
        inp, outp, total = ("__unavailable_input__",), ("__unavailable_output__",), ("total_tokens",)
    return {
        "successful_requests": len(records), "attempts_used_total": int(sum(att)) if att else None,
        "latency_seconds_total": float(lat.sum()) if lat.size else None, "latency_seconds_mean": float(lat.mean()) if lat.size else None,
        "latency_seconds_median": float(np.median(lat)) if lat.size else None, "latency_records": int(lat.size),
        "input_tokens": tot(inp), "output_tokens": tot(outp), "total_tokens": tot(total),
        "recorded_expected_api_cost_usd": float(sum(r.get("expected_api_cost_usd") or 0.0 for r in records)) if kind == "baseline" else None,
    }


# ============================================================================
# 7. Pipeline
# ============================================================================

def preflight() -> tuple[Checks, dict[str, Any]]:
    ck = Checks()
    contract = load_contract(ck)
    self_tests(ck)
    pop = load_population(ck)
    audits = check_audits(ck)
    base, base_counts, spec, spec_counts = {}, {}, {}, {}
    for j in JUDGES:
        base[j], base_counts[j] = load_baseline(ck, j, pop)
        for v in VERIFIERS:
            spec[(j, v)], spec_counts[f"{j}/{v}"] = load_specialist(ck, j, v, pop)
    ident = build_identity_table(ck, pop, base, spec) if ck.status == "PASS" else None
    ape = {str(d.relative_to(ROOT)): sorted(p.name for p in d.iterdir()) if d.is_dir() else None for d in APE_DIRS}
    ctx = {"contract": contract, "pop": pop, "audits": audits, "base": base, "base_counts": base_counts, "spec": spec,
           "spec_counts": spec_counts, "ident": ident,
           "ape": {"status": "NOT_AVAILABLE" if not any(ape.values()) else "ARTIFACTS_PRESENT_UNREVIEWED", "directories": ape}}
    return ck, ctx


def input_hashes() -> dict[str, str]:
    paths = [CANONICAL, ASSIGNMENTS, SPLIT_MANIFEST, ROUTING_PARQUET, ROUTING_MANIFEST, ROUTING_AUDIT, FEATURE_PARQUET,
             FEATURE_MANIFEST, FEATURE_AUDIT, CONTRACT_PATH, *VERIFIER_AUDITS.values()]
    paths += [BASELINE_ROOT / j / f"outer_fold_{k}.jsonl" for j in JUDGES for k in FOLDS]
    paths += [VERIFIER_ROOT / j / f"{v}{s}" for j in JUDGES for v in VERIFIERS for s in (".jsonl", "_manifest.json")]
    return {str(p.relative_to(ROOT)).replace("\\", "/"): sha256_file(p) for p in paths}


def write_integrity(ck: Checks, ctx: dict[str, Any], mode: str) -> Path:
    report = {
        "report": "data_integrity_report", "mode": mode, "created_utc": utc_now(), "status": ck.status,
        "checks_total": len(ck.items), "checks_passed": len(ck.items) - len(ck.failed), "checks_failed": len(ck.failed),
        "failed_checks": ck.failed, "warnings": ck.warnings,
        "population": {"sentences": EXPECTED_N, "queries": EXPECTED_QUERIES, "rows_per_fold": EXPECTED_FOLD_ROWS,
                       "route_counts": EXPECTED_ROUTES},
        "baseline_record_counts": ctx["base_counts"], "specialist_record_counts": ctx["spec_counts"],
        "audits": ctx["audits"], "ape_rag": ctx["ape"],
        "missing_duplicate_mismatch_summary": {
            "missing_predictions": 0 if ck.status == "PASS" else "see failed_checks",
            "duplicate_successful_predictions": 0 if ck.status == "PASS" else "see failed_checks",
            "unexpected_identities": 0 if ck.status == "PASS" else "see failed_checks"},
        "checks": ck.items,
        "evaluator_sha256": sha256_file(Path(__file__)),
    }
    path = OUT / "data_integrity_report.json"
    write_json(path, report)
    if ctx.get("ident") is not None:
        cols = ["judge_id", "outer_fold", "language", "query_id", "sentence_id", "query_key", "context_group_id",
                "routing_decision", "frozen_threshold", "max_special_probability", "gold_factuality",
                "gold_fine_grained_factuality", "vanilla_verdict", "specialist_verdict", "fajc_verdict", "fajc_source"]
        ctx["ident"][cols].to_parquet(guarded_path(OUT / "evaluation_identity_table.parquet"), index=False)
    return path


def run(ctx: dict[str, Any]) -> dict[str, Any]:
    c = ctx["contract"]
    reps, seed = c["14_confidence_intervals"]["replicates"], c["14_confidence_intervals"]["seed"]
    n_perm, perm_seed = c["15_paired_tests"]["permutations"], c["15_paired_tests"]["seed"]
    ident, pop = ctx["ident"], ctx["pop"]
    qcl = Clusters(pop, "query_key")
    gcl = Clusters(pop, "context_group_id")
    mult_q = stratified_multiplicities(qcl.fold, reps, seed)
    mult_g = stratified_multiplicities(gcl.fold, reps, seed)
    signs_q = np.random.default_rng(perm_seed).integers(0, 2, size=(n_perm, qcl.n)).astype(np.float32)
    signs_g = np.random.default_rng(perm_seed).integers(0, 2, size=(n_perm, gcl.n)).astype(np.float32)

    per_judge, folds, langs, routes, tests, strata, sens = {}, [], [], {}, {}, {}, {}
    cells_by_judge = {}
    for j in JUDGES:
        df = ident[ident["judge_id"] == j]
        cells = cells_for(df, qcl)
        cells_by_judge[j] = cells
        s = summarise(cells, mult_q)
        # sklearn cross-check of point estimates
        for sysname in SYSTEMS:
            pred = df[f"{sysname}_bin"].to_numpy()
            if not (math.isclose(s[sysname]["balanced_accuracy"], balanced_accuracy_score(df["gold_bin"], pred))
                    and math.isclose(s[sysname]["cohen_kappa"], cohen_kappa_score(df["gold_bin"], pred))):
                raise IntegrityError(f"Metric cross-check against sklearn failed for {j}/{sysname}")
        s["transitions"] = transitions(df)
        s["practical"] = {"delta_ba_percentage_points": 100 * s["delta_fajc_minus_vanilla"]["balanced_accuracy"],
                          "net_corrected_per_1000_sentences": 1000 * s["transitions"]["net_corrected"] / len(df)}
        per_judge[j] = s

        fold_rows = []
        for k in FOLDS:
            fdf = df[df["outer_fold"] == k]
            fc = cells_for(fdf, qcl)
            fs = summarise(fc, mult_q)
            row = {"judge_id": j, "outer_fold": k, "n": fs["n"], "queries": int(fdf["query_key"].nunique()),
                   "route_ani": int((fdf["routing_decision"] == "ANI").sum()), "route_con": int((fdf["routing_decision"] == "CON").sum()),
                   "route_none": int((fdf["routing_decision"] == "NONE").sum())}
            for sysname in SYSTEMS:
                for k2 in METRIC_KEYS:
                    row[f"{sysname}_{k2}"] = fs[sysname][k2]
            for k2 in DELTA_KEYS:
                row[f"delta_{k2}"] = fs["delta_fajc_minus_vanilla"][k2]
                row[f"delta_{k2}_ci95_low"], row[f"delta_{k2}_ci95_high"] = fs["ci95"]["delta_fajc_minus_vanilla"][k2]
            fold_rows.append(row)
        folds += fold_rows
        fdfm = pd.DataFrame(fold_rows)
        per_judge[j]["unweighted_mean_of_fold_metrics"] = {
            f"{sysname}_{k2}": float(fdfm[f"{sysname}_{k2}"].mean()) for sysname in SYSTEMS for k2 in ("balanced_accuracy", "cohen_kappa", "accuracy", "macro_f1")}

        for lang in sorted(df["language"].unique()):
            ldf = df[df["language"] == lang]
            ls = summarise(cells_for(ldf, qcl), mult_q)
            row = {"judge_id": j, "language": lang, "n": ls["n"], "queries": int(ldf["query_key"].nunique())}
            for sysname in SYSTEMS:
                for k2 in ("balanced_accuracy", "cohen_kappa", "accuracy", "macro_f1", "not_supported_recall", "supported_recall"):
                    row[f"{sysname}_{k2}"] = ls[sysname][k2]
            for k2 in DELTA_KEYS:
                row[f"delta_{k2}"] = ls["delta_fajc_minus_vanilla"][k2]
                row[f"delta_{k2}_ci95_low"], row[f"delta_{k2}_ci95_high"] = ls["ci95"]["delta_fajc_minus_vanilla"][k2]
            langs.append(row)

        rj = {}
        for route in ("ANI", "CON", "NONE"):
            rdf = df[df["routing_decision"] == route]
            rs = summarise(cells_for(rdf, qcl), mult_q)
            rj[route] = {"n": rs["n"], "share_of_population": rs["n"] / len(df),
                         "gold_not_supported_share": float((rdf["gold_bin"] == 0).mean()),
                         "human_router_target_counts": pd.Series(router_target(rdf["gold_fine_grained_factuality"])).value_counts().to_dict(),
                         "vanilla": {k2: rs["vanilla"][k2] for k2 in METRIC_KEYS + ["tn_gold_ns_pred_ns", "fp_gold_ns_pred_s", "fn_gold_s_pred_ns", "tp_gold_s_pred_s"]},
                         "fajc": {k2: rs["fajc"][k2] for k2 in METRIC_KEYS + ["tn_gold_ns_pred_ns", "fp_gold_ns_pred_s", "fn_gold_s_pred_ns", "tp_gold_s_pred_s"]},
                         "delta_accuracy": rs["delta_fajc_minus_vanilla"]["accuracy"],
                         "delta_accuracy_ci95": rs["ci95"]["delta_fajc_minus_vanilla"]["accuracy"],
                         "transitions": transitions(rdf)}
        routes[j] = rj
        strata[j] = failure_strata(df, qcl, mult_q)

        t = permutation_test(cells, signs_q)
        t_mc = mcnemar_tests(df, qcl)
        tests[j] = {"permutation_query_cluster": t, "mcnemar": t_mc,
                    "bootstrap_ci95_delta": s["ci95"]["delta_fajc_minus_vanilla"]}
        gcells = cells_for(df, gcl)
        gs = summarise(gcells, mult_g)
        sens[j] = {"cluster_unit": "context_group_id", "clusters": gcl.n,
                   "delta_balanced_accuracy": gs["delta_fajc_minus_vanilla"]["balanced_accuracy"],
                   "delta_balanced_accuracy_ci95": gs["ci95"]["delta_fajc_minus_vanilla"]["balanced_accuracy"],
                   "permutation_p_two_sided": permutation_test(gcells, signs_g)["balanced_accuracy"]["p_two_sided"]}

    families = {}
    for metric in ("balanced_accuracy", "cohen_kappa", "accuracy", "macro_f1"):
        raw = {j: tests[j]["permutation_query_cluster"][metric]["p_two_sided"] for j in JUDGES}
        adj = holm(raw)
        families[metric] = {"role": "primary" if metric == "balanced_accuracy" else "secondary",
                            "method": "Holm step-down across 3 judges", "alpha": 0.05,
                            "per_judge": {j: {"observed_delta": tests[j]["permutation_query_cluster"][metric]["observed_delta"],
                                              "ci95": tests[j]["bootstrap_ci95_delta"][metric],
                                              "p_raw": raw[j], "p_holm": adj[j], "reject_h0_at_0_05": adj[j] < 0.05}
                                          for j in JUDGES}}

    # Descriptive cross-judge summary: same resampled clusters for all judges.
    deltas = []
    for j in JUDGES:
        bv, bf = system_counts(mult_q @ cells_by_judge[j])
        deltas.append(metrics_from_counts(bf)["balanced_accuracy"] - metrics_from_counts(bv)["balanced_accuracy"])
    cross = {"metric": "mean over 3 judges of ΔBA (FAJC − vanilla)",
             "estimate": float(np.mean([per_judge[j]["delta_fajc_minus_vanilla"]["balanced_accuracy"] for j in JUDGES])),
             "ci95_joint_cluster_bootstrap": pct_ci(np.mean(deltas, axis=0)),
             "role": "descriptive only; not part of any Holm family; sentences are not pooled across judges"}

    # Cost
    cost = {}
    for j in JUDGES:
        b = ctx["base"][j]
        brec = b.to_dict("records")
        ani, con = ctx["spec"][(j, "ani")], ctx["spec"][(j, "con")]
        srec = ani.to_dict("records") + con.to_dict("records")
        routed_keys = set(map(tuple, pd.concat([ani, con])[["outer_fold", "language", "query_id", "sentence_id"]].itertuples(index=False, name=None)))
        b_routed = [r for r in brec if (r["outer_fold"], r["language"], r["query_id"], r["sentence_id"]) in routed_keys]
        b_none = [r for r in brec if (r["outer_fold"], r["language"], r["query_id"], r["sentence_id"]) not in routed_keys]
        sc = ctx["spec_counts"]
        cost[j] = {
            "vanilla_baseline_all_rows": cost_block(brec, "baseline", j),
            "baseline_on_routed_rows": cost_block(b_routed, "baseline", j),
            "baseline_on_none_rows": cost_block(b_none, "baseline", j),
            "specialists_routed_rows": cost_block(srec, "specialist", j),
            "specialist_ani": cost_block(ani.to_dict("records"), "specialist", j),
            "specialist_con": cost_block(con.to_dict("records"), "specialist", j),
            "request_failure_records": {"baseline": ctx["base_counts"][j]["baseline_failure"],
                                        "baseline_run_events": ctx["base_counts"][j]["baseline_run_event"],
                                        "specialist_ani": sc[f"{j}/ani"]["failure"], "specialist_con": sc[f"{j}/con"]["failure"]},
            "llm_calls": {"vanilla": len(brec), "fajc_as_executed_in_study": len(brec) + len(srec),
                          "fajc_as_deployed_under_REPLACE_V1": len(b_none) + len(srec),
                          "additional_calls_as_executed": len(srec), "additional_call_ratio_as_executed": len(srec) / len(brec)},
        }
    nli_rt = ctx["audits"]["nli_feature_extraction_runtime"]
    return {"per_judge": per_judge, "folds": folds, "languages": langs, "routes": routes, "tests": tests,
            "families": families, "sensitivity": sens, "strata": strata, "cross_judge": cross, "cost": cost,
            "nli_runtime": nli_rt, "params": {"bootstrap_reps": reps, "bootstrap_seed": seed, "permutations": n_perm,
                                              "permutation_seed": perm_seed, "query_clusters": qcl.n, "context_groups": gcl.n}}


# ============================================================================
# 8. Reporting
# ============================================================================

def f3(x: Any) -> str:
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.3f}"


def ci(x: list) -> str:
    return "n/a" if not x or x[0] is None else f"[{x[0]:+.3f}, {x[1]:+.3f}]"


def pval(p: float | None) -> str:
    return "n/a" if p is None else ("<0.0001" if p < 1e-4 else f"{p:.4f}")


def tok(block: dict[str, Any]) -> str:
    t = block.get("total")
    return "unavailable" if t is None else f"{int(t):,}" + ("" if block["records_with_field"] == block["records"] else f" ({block['records_with_field']}/{block['records']} rec.)")


def build_report(R: dict[str, Any], ctx: dict[str, Any], ck: Checks, manifest: dict[str, Any]) -> str:
    L: list[str] = []
    a = L.append
    pj, fam = R["per_judge"], R["families"]
    a("# FAJC-RAG vs. vanilla judge — five-fold held-out outer-test evaluation (v1.0)\n")
    a(f"Generated {manifest['created_utc']} by `fajc_outer_test_evaluation_v1_0.py` (sha256 `{manifest['evaluator_sha256'][:16]}…`). "
      f"Contract `evaluation_contract.json` sha256 `{manifest['contract_sha256'][:16]}…`. No provider calls were made.\n")
    a("## 1. Methodology (summary)\n")
    a("- **Population:** all 1,352 MEMERAG-EXT answer sentences (750 queries, 5 languages). Each sentence is held out in exactly one of five query-grouped outer folds (274/277/271/261/269).")
    a("- **Target:** human-majority `gold_factuality` (Supported 986 / Not Supported 366).")
    a("- **Vanilla:** each judge's `baseline-factuality-v1` verdict.")
    a("- **FAJC-RAG (rule REPLACE_V1, confirmed before scoring):** an outer-fold-specific NLI router (frozen on development/calibration data) sends each sentence to ANI, CON or NONE. ANI/CON rows take the *same judge's* specialist verdict; NONE rows keep the same judge's vanilla verdict.")
    a(f"- **Inference:** paired query-cluster bootstrap stratified by fold ({R['params']['bootstrap_reps']:,} reps, seed {R['params']['bootstrap_seed']}) for 95% percentile CIs. Two-sided paired cluster permutation test ({R['params']['permutations']:,} within-query swaps, seed {R['params']['permutation_seed']}). {R['params']['query_clusters']} query clusters.")
    a("- **Primary endpoint:** ΔBA = BA(FAJC) − BA(vanilla) per judge, Holm-adjusted across 3 judges. Secondary: Δκ, Δaccuracy, Δmacro-F1, each its own Holm×3 family. Everything else is descriptive.\n")
    a("## 2. Data integrity\n")
    a(f"Integrity status **{ck.status}**: {len(ck.items) - len(ck.failed)}/{len(ck.items)} checks passed. "
      "The checks cover hash locks on canonical/split/routing inputs, ANI/CON/routing/NLI audits (PASS, 0 problems), and byte-identity of every specialist JSONL with its audited hash. "
      "Each judge had exactly one successful baseline prediction for all 1,352 identities and exactly one specialist prediction for each of its 411 ANI- and 176 CON-routed identities. There were no duplicate or unexpected keys and no type coercion. "
      "Failure-history records were preserved and excluded from predictions. Routing was recomputed from the stored probabilities and frozen thresholds.\n")
    if ck.warnings:
        a("Warnings (do not block scoring):\n")
        for w in ck.warnings:
            a(f"- {w['warning']}: {w['detail']}")
        a("")
    a("Route distribution (identical for all judges): ANI 411 (30.4%), CON 176 (13.0%), NONE 765 (56.6%).\n")
    a("## 3. Primary and secondary results (pooled out-of-fold, n = 1,352 per judge)\n")
    a("| Judge | BA vanilla | BA FAJC | ΔBA [95% CI] | perm. p | Holm p | κ vanilla | κ FAJC | Δκ [95% CI] | Holm p (κ) |")
    a("|---|---|---|---|---|---|---|---|---|---|")
    for j in JUDGES:
        s, b, k = pj[j], fam["balanced_accuracy"]["per_judge"][j], fam["cohen_kappa"]["per_judge"][j]
        a(f"| {JUDGES[j]['label']} | {f3(s['vanilla']['balanced_accuracy'])} {ci(s['ci95']['vanilla']['balanced_accuracy']).replace('+', '')} | "
          f"{f3(s['fajc']['balanced_accuracy'])} {ci(s['ci95']['fajc']['balanced_accuracy']).replace('+', '')} | "
          f"**{b['observed_delta']:+.3f}** {ci(b['ci95'])} | {pval(b['p_raw'])} | {pval(b['p_holm'])} | "
          f"{f3(s['vanilla']['cohen_kappa'])} | {f3(s['fajc']['cohen_kappa'])} | {k['observed_delta']:+.3f} {ci(k['ci95'])} | {pval(k['p_holm'])} |")
    a("")
    a("| Judge | Acc vanilla | Acc FAJC | ΔAcc [95% CI] | Holm p | clustered McNemar p | Macro-F1 vanilla | Macro-F1 FAJC | ΔMacro-F1 [95% CI] | Holm p |")
    a("|---|---|---|---|---|---|---|---|---|---|")
    for j in JUDGES:
        s, ac, mf = pj[j], fam["accuracy"]["per_judge"][j], fam["macro_f1"]["per_judge"][j]
        mc = R["tests"][j]["mcnemar"]["clustered_mcnemar_durkalski_2003"]["p_value"]
        a(f"| {JUDGES[j]['label']} | {f3(s['vanilla']['accuracy'])} | {f3(s['fajc']['accuracy'])} | {ac['observed_delta']:+.3f} {ci(ac['ci95'])} | {pval(ac['p_holm'])} | {pval(mc)} | "
          f"{f3(s['vanilla']['macro_f1'])} | {f3(s['fajc']['macro_f1'])} | {mf['observed_delta']:+.3f} {ci(mf['ci95'])} | {pval(mf['p_holm'])} |")
    a("")
    a("### Per-class metrics and confusion matrices\n")
    a("| Judge | System | NS precision | NS recall | NS F1 | S precision | S recall | S F1 | TN (NS→NS) | FP (NS→S) | FN (S→NS) | TP (S→S) |")
    a("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for j in JUDGES:
        for sysname in SYSTEMS:
            m = pj[j][sysname]
            a(f"| {JUDGES[j]['label']} | {sysname} | {f3(m['not_supported_precision'])} | {f3(m['not_supported_recall'])} | {f3(m['not_supported_f1'])} | "
              f"{f3(m['supported_precision'])} | {f3(m['supported_recall'])} | {f3(m['supported_f1'])} | {int(m['tn_gold_ns_pred_ns'])} | {int(m['fp_gold_ns_pred_s'])} | {int(m['fn_gold_s_pred_ns'])} | {int(m['tp_gold_s_pred_s'])} |")
    a("\nSupport: Not Supported (NS) = 366, Supported (S) = 986. Confusion cells are written gold→prediction.\n")
    a("### Prediction transitions (vanilla → FAJC), whole population\n")
    a("| Judge | changed | S→NS | NS→S | incorrect→correct | correct→incorrect | net corrected | net per 1,000 |")
    a("|---|---|---|---|---|---|---|---|")
    for j in JUDGES:
        t = pj[j]["transitions"]
        a(f"| {JUDGES[j]['label']} | {t['n'] - t['verdict_unchanged']} | {t['changed_supported_to_not_supported']} | {t['changed_not_supported_to_supported']} | "
          f"{t['incorrect_to_correct']} | {t['correct_to_incorrect']} | {t['net_corrected']:+d} | {pj[j]['practical']['net_corrected_per_1000_sentences']:+.1f} |")
    a("")
    cj = R["cross_judge"]
    a(f"Cross-judge descriptive summary: mean ΔBA over the three judges = {cj['estimate']:+.3f} {ci(cj['ci95_joint_cluster_bootstrap'])}. "
      "This uses a joint cluster bootstrap and is not a pooled test, since the same sentence judged by three models is not three independent observations.\n")
    a("### Sensitivity: context-group clusters (736)\n")
    a("| Judge | ΔBA | 95% CI | permutation p |")
    a("|---|---|---|---|")
    for j in JUDGES:
        s = R["sensitivity"][j]
        a(f"| {JUDGES[j]['label']} | {s['delta_balanced_accuracy']:+.3f} | {ci(s['delta_balanced_accuracy_ci95'])} | {pval(s['permutation_p_two_sided'])} |")
    a("")
    a("### Diagnostic: exact sentence-level McNemar (independence assumption violated)\n")
    a("| Judge | b (vanilla✓ FAJC✗) | c (vanilla✗ FAJC✓) | exact p |")
    a("|---|---|---|---|")
    for j in JUDGES:
        m = R["tests"][j]["mcnemar"]
        a(f"| {JUDGES[j]['label']} | {m['discordant_vanilla_correct_fajc_wrong']} | {m['discordant_vanilla_wrong_fajc_correct']} | {pval(m['exact_mcnemar_sentence_level']['p_two_sided'])} |")
    a("")
    a("## 4. Fold-level results\n")
    a("| Judge | Fold | n | ANI/CON/NONE | BA vanilla | BA FAJC | ΔBA [95% CI] | Acc vanilla | Acc FAJC |")
    a("|---|---|---|---|---|---|---|---|---|")
    for r in R["folds"]:
        a(f"| {JUDGES[r['judge_id']]['label']} | {r['outer_fold']} | {r['n']} | {r['route_ani']}/{r['route_con']}/{r['route_none']} | {f3(r['vanilla_balanced_accuracy'])} | {f3(r['fajc_balanced_accuracy'])} | "
          f"{r['delta_balanced_accuracy']:+.3f} {ci([r['delta_balanced_accuracy_ci95_low'], r['delta_balanced_accuracy_ci95_high']])} | {f3(r['vanilla_accuracy'])} | {f3(r['fajc_accuracy'])} |")
    a("\nUnweighted mean of the five fold BAs (shown for reference; the pooled values above are the endpoint):\n")
    for j in JUDGES:
        u = pj[j]["unweighted_mean_of_fold_metrics"]
        a(f"- {JUDGES[j]['label']}: vanilla {f3(u['vanilla_balanced_accuracy'])}, FAJC {f3(u['fajc_balanced_accuracy'])}")
    a("\n## 5. Routing diagnostics (descriptive; route-conditioned subsets are selected, not random)\n")
    a("| Judge | Route | n | gold NS share | Acc vanilla | Acc FAJC | ΔAcc [95% CI] | NS recall van→FAJC | S recall van→FAJC | inc→cor | cor→inc |")
    a("|---|---|---|---|---|---|---|---|---|---|---|")
    for j in JUDGES:
        for route in ("ANI", "CON", "NONE"):
            r = R["routes"][j][route]
            a(f"| {JUDGES[j]['label']} | {route} | {r['n']} | {f3(r['gold_not_supported_share'])} | {f3(r['vanilla']['accuracy'])} | {f3(r['fajc']['accuracy'])} | "
              f"{r['delta_accuracy']:+.3f} {ci(r['delta_accuracy_ci95'])} | {f3(r['vanilla']['not_supported_recall'])}→{f3(r['fajc']['not_supported_recall'])} | "
              f"{f3(r['vanilla']['supported_recall'])}→{f3(r['fajc']['supported_recall'])} | {r['transitions']['incorrect_to_correct']} | {r['transitions']['correct_to_incorrect']} |")
    r0 = R["routes"][next(iter(JUDGES))]
    a("\nHuman router-target composition of each route (gold fine-grained category mapped to ANI/CON/NONE; same for all judges):\n")
    for route in ("ANI", "CON", "NONE"):
        a(f"- routed {route}: {r0[route]['human_router_target_counts']}")
    a("\nNONE rows are identical to vanilla by construction (Δ = 0). Routed-subset accuracies describe specialists on router-selected, NS-enriched cases and are not comparable with population-level metrics.\n")
    a("### Failure-conditioned rates (as in the baseline analysis)\n")
    a("| Judge | Category | role | n | P(pred S) vanilla | P(pred S) FAJC | Δ [95% CI] |")
    a("|---|---|---|---|---|---|---|")
    for j in JUDGES:
        for r in R["strata"][j]:
            if r["role"] == "exploratory":
                continue
            a(f"| {JUDGES[j]['label']} | {r['category']} | {r['role']} | {r['n']} | {f3(r['vanilla_p_pred_supported'])} | {f3(r['fajc_p_pred_supported'])} | {r['delta_p_pred_supported']:+.3f} {ci(r['delta_ci95'])} |")
    a("\nFor failure categories, P(pred Supported) is the miss rate (lower is better). For control categories it is 1 − false-rejection rate (higher is better). Exploratory rare categories are in `per_judge_metrics.json`.\n")
    a("## 6. Language-level results (exploratory)\n")
    a("| Judge | Lang | n | BA vanilla | BA FAJC | ΔBA [95% CI] |")
    a("|---|---|---|---|---|---|")
    for r in R["languages"]:
        a(f"| {JUDGES[r['judge_id']]['label']} | {r['language']} | {r['n']} | {f3(r['vanilla_balanced_accuracy'])} | {f3(r['fajc_balanced_accuracy'])} | {r['delta_balanced_accuracy']:+.3f} {ci([r['delta_balanced_accuracy_ci95_low'], r['delta_balanced_accuracy_ci95_high']])} |")
    a("\n## 7. Efficiency and cost (measured values only)\n")
    a("| Judge | Stage | requests | total tokens | input tokens | output tokens | latency total (s) | latency mean (s) |")
    a("|---|---|---|---|---|---|---|---|")
    for j in JUDGES:
        cj_ = R["cost"][j]
        for stage, lab in (("vanilla_baseline_all_rows", "baseline, all rows"), ("baseline_on_routed_rows", "baseline, routed rows"),
                           ("specialists_routed_rows", "specialists (ANI+CON)")):
            b = cj_[stage]
            a(f"| {JUDGES[j]['label']} | {lab} | {b['successful_requests']} | {tok(b['total_tokens'])} | {tok(b['input_tokens'])} | {tok(b['output_tokens'])} | "
              f"{b['latency_seconds_total']:.0f} | {b['latency_seconds_mean']:.2f} |")
    a("")
    for j in JUDGES:
        c_ = R["cost"][j]
        a(f"- {JUDGES[j]['label']}: LLM calls vanilla {c_['llm_calls']['vanilla']}; FAJC as executed {c_['llm_calls']['fajc_as_executed_in_study']} "
          f"(+{100 * c_['llm_calls']['additional_call_ratio_as_executed']:.1f}%); FAJC as deployed under REPLACE_V1 {c_['llm_calls']['fajc_as_deployed_under_REPLACE_V1']} "
          f"(routed rows need no baseline call). Item-level failure records: {c_['request_failure_records']}.")
    nr = R["nli_runtime"]
    a(f"- NLI router feature extraction (all 1,352 rows, one run, shared by all judges): elapsed {nr.get('elapsed_seconds')} s on device `{nr.get('device')}`.")
    a("- Monetary cost: every record has `expected_api_cost_usd = 0.0` (local Ollama and free provider tiers). No pricing source exists in the repository, so no paid-tier estimate is made. "
      "Token data is missing for the Gemini baseline input/output split (only `total_tokens` is recorded) and for all Qwen specialist calls (`usage` is empty). These cells are shown as unavailable and are not imputed.\n")
    a("## 8. APE-RAG comparison\n")
    a(f"Status **{ctx['ape']['status']}**: `experiments/runs/ape/` and `reports/ape/` contain no prediction artefacts and no APE runner exists. No third-system comparison is possible, and none is approximated.\n")
    a("## 9. Limitations\n")
    a("- **Composition rule** REPLACE_V1 is not written in any pre-existing repository file. The user confirmed it before scoring, and it was frozen in the contract. A veto/OR rule was not evaluated.")
    a("- **Prompt status:** specialist prompts carry `-development` version tags. They were frozen and hash-checked for this run, but they were developed on the same outer-training data as the router.")
    a("- **Router selection:** routes come from development-fitted, calibration-thresholded routers. Route-conditioned results reflect selection effects.")
    a("- **Baseline audits:** Qwen folds 2–4 have no standalone audit file in the repository, and Qwen fold 1 relies on the forensic hash audit after earlier auditor-side FAILs. All baseline records were revalidated here.")
    a("- **Prior bug:** the accuracy-difference CIs in `reports/baseline_analysis_v1/baseline_pairwise_differences.csv` are inflated (`scripts/27` divides by resampled query count). They are not used here.")
    a("- **Generalisation:** one benchmark (MEMERAG-EXT), 1,352 sentences, 750 queries. Cluster-level uncertainty is substantial, and per-fold and per-language strata are small.")
    a("- **Latency comparability:** the Qwen baseline and Qwen specialist runs were executed on different hosts. The baseline manifests record `/kaggle/working/...` output paths, and a specialist failure record shows a local Windows connection error (`WinError 10061`). The baseline-vs-specialist latency difference therefore cannot reliably be attributed to the FAJC-RAG method. Hosted-provider latencies also include queueing and rate-limit effects that were not controlled.")
    a("- **Other:** the NLI checkpoint's upstream training data has not been audited for overlap with the benchmark. Usage fields differ by provider.\n")
    return "\n".join(L)


def interpretation(R: dict[str, Any]) -> str:
    L = ["## 10. Interpretation (generated from the pre-registered decision rule)\n"]
    fam = R["families"]["balanced_accuracy"]["per_judge"]
    for j in JUDGES:
        d = fam[j]
        direction = "higher" if d["observed_delta"] > 0 else "lower" if d["observed_delta"] < 0 else "equal"
        sig = d["reject_h0_at_0_05"]
        L.append(f"- **{JUDGES[j]['label']}:** FAJC-RAG balanced accuracy is {direction} by {abs(d['observed_delta']) * 100:.1f} pp "
                 f"(95% CI {ci(d['ci95'])}; Holm-adjusted p = {pval(d['p_holm'])}). "
                 + ("This difference is statistically supported at family-wise α = 0.05." if sig
                    else "This difference is **not** statistically supported at family-wise α = 0.05."))
    L.append("\nSecondary families (Holm×3 each; supporting evidence only):")
    for m in ("cohen_kappa", "accuracy", "macro_f1"):
        parts = []
        for j in JUDGES:
            d = R["families"][m]["per_judge"][j]
            parts.append(f"{JUDGES[j]['label']} {d['observed_delta']:+.3f} (Holm p {pval(d['p_holm'])}{', significant' if d['reject_h0_at_0_05'] else ''})")
        L.append(f"- Δ{m}: " + "; ".join(parts))
    for j in JUDGES:
        b, a_ = R["families"]["balanced_accuracy"]["per_judge"][j], R["families"]["accuracy"]["per_judge"][j]
        if a_["reject_h0_at_0_05"] and not b["reject_h0_at_0_05"]:
            v, f = R["per_judge"][j]["vanilla"], R["per_judge"][j]["fajc"]
            L.append(f"- Note ({JUDGES[j]['label']}): Δaccuracy is significant but the primary ΔBA is not. Compared with vanilla, the FAJC-RAG predictions for this judge "
                     f"have higher Supported recall ({v['supported_recall']:.3f}→{f['supported_recall']:.3f}) and lower Not Supported recall "
                     f"({v['not_supported_recall']:.3f}→{f['not_supported_recall']:.3f}). Supported is the majority class (73% of sentences), so accuracy weights "
                     "Supported recall more heavily than balanced accuracy does. The two metrics can therefore diverge, as observed here. This is a description of the "
                     "observed metrics, not evidence for a specific mechanism.")
    L.append("\nPractical significance and cost:")
    for j in JUDGES:
        p, c = R["per_judge"][j]["practical"], R["cost"][j]
        L.append(f"- {JUDGES[j]['label']}: {p['delta_ba_percentage_points']:+.1f} pp BA; net {p['net_corrected_per_1000_sentences']:+.1f} correct verdicts per 1,000 sentences; "
                 f"{c['llm_calls']['additional_calls_as_executed']} extra specialist calls as executed (+{100 * c['llm_calls']['additional_call_ratio_as_executed']:.1f}%), "
                 f"or the same {c['llm_calls']['fajc_as_deployed_under_REPLACE_V1']} LLM calls as vanilla if deployed with REPLACE_V1, plus NLI routing on every sentence.")
    L.append("\nStatistical support is judged only on the primary family. Secondary metrics, routes, folds and languages are context, not confirmation.")
    return "\n".join(L) + "\n"


def write_run_outputs(R: dict[str, Any], ctx: dict[str, Any], ck: Checks) -> list[Path]:
    tables = OUT / "reports/tables"
    written: list[Path] = []

    def jw(name: str, obj: Any) -> None:
        write_json(OUT / name, obj)
        written.append(OUT / name)

    jw("per_judge_metrics.json", {"population_n": EXPECTED_N, "per_judge": R["per_judge"], "failure_strata": R["strata"],
                                  "cross_judge_descriptive": R["cross_judge"], "metric_definitions": {
                                      "balanced_accuracy": "(recall_S + recall_NS)/2", "cohen_kappa": "Cohen's kappa vs gold",
                                      "macro_f1": "mean of per-class F1 (zero_division=0)", "positive_note": "S = Supported (1), NS = Not Supported (0)"}})
    jw("fold_metrics.json", {"folds": R["folds"], "note": "pooled out-of-fold metrics are in per_judge_metrics.json; unweighted fold means are in per_judge[*].unweighted_mean_of_fold_metrics"})
    jw("language_metrics.json", {"languages": R["languages"], "role": "exploratory"})
    jw("routing_diagnostics.json", {"routes": R["routes"], "role": "diagnostic; route-conditioned selection effects apply"})
    jw("statistical_tests.json", {"primary_and_secondary_families": R["families"], "per_judge_tests": R["tests"],
                                  "sensitivity_context_group": R["sensitivity"], "parameters": R["params"],
                                  "null_hypothesis": ctx["contract"]["15_paired_tests"]["null_hypothesis"]})
    jw("cost_analysis.json", {"per_judge": R["cost"], "nli_router_runtime": R["nli_runtime"],
                              "monetary": "recorded expected_api_cost_usd only; no pricing estimate"})
    for name, df in (("fold_metrics.csv", pd.DataFrame(R["folds"])), ("language_metrics.csv", pd.DataFrame(R["languages"]))):
        write_csv(tables / name, df)
        written.append(tables / name)
    overall = []
    for j in JUDGES:
        for sysname in SYSTEMS:
            row = {"judge_id": j, "system": sysname, "n": R["per_judge"][j]["n"]}
            for k in METRIC_KEYS:
                row[k] = R["per_judge"][j][sysname][k]
                row[f"{k}_ci95_low"], row[f"{k}_ci95_high"] = R["per_judge"][j]["ci95"][sysname][k]
            overall.append(row)
    write_csv(tables / "overall_metrics.csv", pd.DataFrame(overall))
    written.append(tables / "overall_metrics.csv")
    fam_rows = [{"metric": m, "role": f["role"], "judge_id": j, **{k: v for k, v in d.items() if k != "ci95"},
                 "ci95_low": d["ci95"][0], "ci95_high": d["ci95"][1]} for m, f in R["families"].items() for j, d in f["per_judge"].items()]
    write_csv(tables / "paired_tests.csv", pd.DataFrame(fam_rows))
    written.append(tables / "paired_tests.csv")
    strata_rows = [{"judge_id": j, **{k: v for k, v in r.items() if k != "delta_ci95"}, "delta_ci95_low": r["delta_ci95"][0],
                    "delta_ci95_high": r["delta_ci95"][1]} for j in JUDGES for r in R["strata"][j]]
    write_csv(tables / "failure_strata.csv", pd.DataFrame(strata_rows))
    written.append(tables / "failure_strata.csv")
    return written


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--preflight-only", action="store_true", help="validate inputs, audits and identities; compute no metrics")
    g.add_argument("--run", action="store_true", help="run preflight, then score (only if preflight PASSes)")
    args = ap.parse_args()

    started = utc_now()
    print("FAJC-RAG outer-test evaluation v1.0 — offline; no provider calls")
    ck, ctx = preflight()
    mode = "preflight_only" if args.preflight_only else "run"
    rpt = write_integrity(ck, ctx, mode)
    print(f"Integrity: {ck.status}  ({len(ck.items) - len(ck.failed)}/{len(ck.items)} checks passed, {len(ck.warnings)} warnings)")
    for w in ck.warnings:
        print(f"  WARNING {w['warning']}: {w['detail']}")
    for f in ck.failed:
        print(f"  FAILED {f['check']}: {json.dumps(to_jsonable(f['detail']))[:400]}")
    print(f"Wrote {rpt.relative_to(ROOT)}")
    if ck.status != "PASS":
        print("STOP: integrity gate failed; no metrics computed.")
        return 2
    if args.preflight_only:
        for j in JUDGES:
            t = ctx["ident"][ctx["ident"]["judge_id"] == j]
            print(f"  {j}: rows={len(t)} routed ANI={int((t.routing_decision == 'ANI').sum())} CON={int((t.routing_decision == 'CON').sum())} "
                  f"NONE={int((t.routing_decision == 'NONE').sum())}  FAJC sources={t.fajc_source.value_counts().to_dict()}")
        print("Preflight PASS. No metrics computed.")
        return 0

    R = run(ctx)
    written = write_run_outputs(R, ctx, ck)
    manifest = {
        "experiment_id": "EXP5_FAJC_OUTER_TEST_EVALUATION_V1_0", "status": "COMPLETE", "created_utc": utc_now(), "started_utc": started,
        "evaluator": "fajc_outer_test_evaluation_v1_0.py", "evaluator_sha256": sha256_file(Path(__file__)),
        "git_head": git_head(), "contract_sha256": sha256_file(CONTRACT_PATH), "composition_rule": "REPLACE_V1",
        "parameters": R["params"], "input_sha256": input_hashes(),
        "environment": {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__,
                        "scipy": __import__("scipy").__version__, "sklearn": __import__("sklearn").__version__},
        "provider_calls_made": False, "historical_artifacts_modified": False, "gold_labels_sent_to_provider": False,
        "integrity_status": ck.status,
    }
    report = build_report(R, ctx, ck, manifest) + "\n" + interpretation(R)
    write_text(OUT / "reports/final_evaluation_report.md", report)
    written += [OUT / "reports/final_evaluation_report.md", OUT / "data_integrity_report.json", OUT / "evaluation_identity_table.parquet"]
    manifest["outputs_sha256"] = {str(p.relative_to(ROOT)).replace("\\", "/"): sha256_file(p) for p in written}
    write_json(OUT / "evaluation_manifest.json", manifest)
    print("Run complete. Primary endpoint (ΔBA, Holm×3):")
    for j, d in R["families"]["balanced_accuracy"]["per_judge"].items():
        print(f"  {j:24s} ΔBA={d['observed_delta']:+.4f} CI={ci(d['ci95'])} p={pval(d['p_raw'])} p_holm={pval(d['p_holm'])}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except IntegrityError as exc:
        print(f"INTEGRITY ERROR: {exc}", file=sys.stderr)
        sys.exit(2)
