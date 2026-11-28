#!/usr/bin/env python
"""Independent statistical review v1.1 of the FAJC-RAG outer-test evaluation.

v1.1 changes ONLY freeze verification and file plumbing relative to the frozen v1.0 script
(SHA-256 219a02975025ea8bdf4efd4a3517eb74f8d185306781cbd0f54018ea186eb7ec). It re-uses the frozen v1.0
structural preflight report (no further gold-label access) and locks script, protocol, self-test report,
preflight report, identity-table hash and every source input by SHA-256. All statistics are unchanged.

Second, independently written implementation of the frozen evaluation contract
FAJC_RAG_OUTER_TEST_EVALUATION_CONTRACT_V1_0. It was written from the contract
(evaluation_contract.json/.md + contract_erratum.md) and the raw inputs only.
It does not import, read or execute the existing evaluator or its outputs, except
in --compare mode, which reads three named output files after user approval.

Modes
  --selftest   synthetic data only; verifies every statistical routine.
  --preflight  DISABLED in v1.1 (the frozen v1.0 preflight report is reused, read-only).
  --verify-freeze  hash-only verification of the v1.1 freeze (no data parsing, no labels).
  --run        (requires freeze + --approved-by-user) full analysis + stability study.
  --compare    (requires freeze + --approved-by-user and a completed --run) compares
               with the existing evaluation outputs.
  --compare-schema  (requires freeze + --approved-by-user) writes the key paths (values redacted) of the
               existing outputs so a mapping can be written blind to values.
  --freeze     writes freeze_manifest_v1_1.json (script, protocol, self-test, preflight,
               identity-table and source-input hashes).

All outputs are written only to this script's directory. No network access.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import io
import json
import math
import os
import platform
import re
import sys
import time
import tracemalloc
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# --------------------------------------------------------------------------------------
# Locations and locked constants (copied from the contract by hand)
# --------------------------------------------------------------------------------------
OUT_DIR = Path(__file__).resolve().parent
ROOT = OUT_DIR.parents[3]  # .../experiments/runs/research_validation_v1_0/gap2... -> repo root
SCRIPT_PATH = Path(__file__).resolve()
PROTOCOL_PATH = OUT_DIR / "validation_protocol_v1_1.md"
FREEZE_PATH = OUT_DIR / "freeze_manifest_v1_1.json"
SELFTEST_PATH = OUT_DIR / "selftest_report_v1_1.json"
# v1.1: the structural preflight is NOT re-run (no further gold-label access). The frozen v1.0
# preflight report is reused read-only and locked by hash, together with the v1.0 freeze anchors.
V10_DIR = OUT_DIR.parent / "gap2_independent_statistical_review"
PREFLIGHT_PATH = V10_DIR / "preflight_report.json"
V10_FREEZE_PATH = V10_DIR / "freeze_manifest.json"
DEVIATION_RECORD = V10_DIR / "PROCEDURAL_DEVIATION_001_gold_label_access.md"
V10_SCRIPT_SHA256 = "219a02975025ea8bdf4efd4a3517eb74f8d185306781cbd0f54018ea186eb7ec"
V10_FREEZE_SHA256 = "9dde0e52a3cb988fee89c73deea672c04923fb95a4f39183c1412d23725c6bf4"
V10_PREFLIGHT_SHA256 = "b627db418b6a3bc58fd76cd1f881197b0f35527c76d58f1172136960ad9777c7"
V10_IDENTITY_SHA256 = "cc689c151fb69d8fe8a19ecb812e7f138939dfbde0133e31bc4ffe98608aaf6c"
RUN_PATH = OUT_DIR / "run_results.json"

EVAL_DIR = ROOT / "experiments/runs/fajc_rag/outer_test_evaluation_v1_0"
CONTRACT_JSON = EVAL_DIR / "evaluation_contract.json"
CONTRACT_MD = EVAL_DIR / "evaluation_contract.md"
CONTRACT_ERRATUM = EVAL_DIR / "contract_erratum.md"
CONTRACT_JSON_SHA256 = "d48b5946f2658c67bf133ed709f556aa9a339007d4845f1af24472a2689a77bb"  # from erratum
CONTRACT_MD_SHA256 = "ea3622496ea554646f532a440fc421b073ad4929162a2dd4e69c17fe3c02772e"  # from erratum
REFERENCE_OUTPUTS = ["statistical_tests.json", "per_judge_metrics.json", "fold_metrics.json"]

CANONICAL = ROOT / "data/processed/memerag_ext_canonical.parquet"
CANONICAL_SHA256 = "8ff748cee9d31600c4ac003b014c7e36d85d083c8300650c9a1c9b7ca3853ad1"
ASSIGN = ROOT / "splits/memerag_ext_nested_assignments.parquet"
ASSIGN_SHA256 = "a5691dcb56fc793bd6356c27ce766fdbc930456176771f20713e53ae45f39164"
ROUTING = ROOT / "experiments/runs/fajc_rag/outer_test_routing_v1_2/outer_test_routing.parquet"
ROUTING_SHA256 = "2c280a21b2c22197e751165832685236c330577a634be7e453fef2076712b916"
ROUTING_MANIFEST = ROOT / "experiments/runs/fajc_rag/outer_test_routing_v1_2/routing_manifest.json"
ROUTING_AUDIT = ROOT / "experiments/runs/fajc_rag/outer_test_routing_v1_2/routing_independent_audit.json"
NLI_AUDIT = ROOT / "experiments/runs/fajc_rag/outer_test_nli_features_v1_2/nli_outer_test_independent_audit.json"
ANI_AUDIT = ROOT / "experiments/runs/fajc_rag/outer_test_verifier_audits_v1_2/ani_independent_audit_v1_2.json"
CON_AUDIT = ROOT / "experiments/runs/fajc_rag/outer_test_verifier_audits_v1_2/con_independent_audit_v1_0.json"
BASELINE_DIR = ROOT / "experiments/runs/baseline"
VERIFIER_DIR = ROOT / "experiments/runs/fajc_rag/outer_test_verifiers_v1_2"

GOLD_COL = "gold_factuality"
FINE_COL = "gold_fine_grained_factuality"
LABELS = ("Not Supported", "Supported")
LABEL_TO_INT = {"Not Supported": 0, "Supported": 1}
EXPECTED_GOLD_COUNTS = {"Supported": 986, "Not Supported": 366}
N_SENT = 1352
N_QUERIES = 750
N_CONTEXT_GROUPS = 736
FOLDS = (0, 1, 2, 3, 4)
EXPECTED_ROWS_PER_FOLD = {0: 274, 1: 277, 2: 271, 3: 261, 4: 269}
EXPECTED_QUERIES_PER_FOLD = 150
EXPECTED_ROUTES = {"ANI": 411, "CON": 176, "NONE": 765}
FROZEN_THRESHOLDS = {0: 0.52, 1: 0.34, 2: 0.40, 3: 0.38, 4: 0.36}
ROUTING_MANIFEST_STATUS = "OUTER_TEST_ROUTING_AUDITED_PASS"

JUDGES = {
    "local_qwen3_8b": {"provider": "ollama", "model": "qwen3:8b"},
    "gemini_3_5_flash_lite": {"provider": "google_gemini", "model": "gemini-3.5-flash-lite"},
    "groq_gpt_oss_120b": {"provider": "groq", "model": "openai/gpt-oss-120b"},
}
JUDGE_ORDER = tuple(JUDGES)
BASELINE_SUCCESS_TYPE = "baseline_judgment"
BASELINE_NONPRED_TYPES = {"baseline_failure", "baseline_run_event"}
BASELINE_PROMPT_VERSION = "baseline-factuality-v1"
BASELINE_SEED = 42
SPEC = {
    "ANI": {"file": "ani.jsonl", "prompt_version": "fajc-ani-v2-development",
            "instr_sha": "b63625854a3d58244539689f18c72ecc0c444e6018f25499a999db2f3445462b",
            "expected": 411, "verifier": "ani"},
    "CON": {"file": "con.jsonl", "prompt_version": "fajc-con-v0-development",
            "instr_sha": "03136fe8aa89f55676c7758d65b313264f7326f5136c2e6ff421e75c0c1445d3",
            "expected": 176, "verifier": "con"},
}
SPEC_SUCCESS_TYPE = "fajc_outer_test_verifier_judgment"
SPEC_NONPRED_TYPES = {"fajc_outer_test_verifier_failure"}
SPEC_SCHEMA = "fajc-verifier-schema-v1"

# Statistical settings (contract sections 14, 15, 17) + this review's pre-declared extras
ALPHA = 0.05
B_CONTRACT = 10_000
BOOT_SEED = 42
PERM_SEED = 43
B_LARGE = 100_000
CHUNK = 10_000  # fixed: for B a multiple of CHUNK, the first B_CONTRACT replicates of the B_LARGE run equal the B_CONTRACT run
EXTRA_BOOT_SEEDS = tuple(range(1001, 1021))  # 20 pre-declared seeds
EXTRA_PERM_SEEDS = tuple(range(2001, 2021))  # paired one-to-one with EXTRA_BOOT_SEEDS
TIE_EPS = 1e-12  # |D*| >= |Dobs| - TIE_EPS counts as "at least as extreme"
CI_PERCENTILES = (2.5, 97.5)
TESTED_METRICS = ("balanced_accuracy", "cohen_kappa", "accuracy", "macro_f1")
PRIMARY = "balanced_accuracy"
SYSTEMS = ("vanilla", "fajc")

METRIC_NAMES = (
    "accuracy", "balanced_accuracy", "cohen_kappa", "macro_precision", "macro_recall", "macro_f1",
    "precision_not_supported", "recall_not_supported", "f1_not_supported",
    "precision_supported", "recall_supported", "f1_supported",
)


# --------------------------------------------------------------------------------------
# I/O guards
# --------------------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _safe_out(path: Path) -> Path:
    p = Path(path).resolve()
    if p.parent != OUT_DIR:
        raise PermissionError(f"refusing to write outside {OUT_DIR}: {p}")
    return p


def write_json(path: Path, obj) -> str:
    p = _safe_out(path)
    data = json.dumps(obj, indent=2, sort_keys=False, default=_json_default, allow_nan=True).encode("utf-8")
    with open(p, "wb") as fh:
        fh.write(data)
    return hashlib.sha256(data).hexdigest()


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def env_versions() -> dict:
    import scipy
    return {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__, "platform": platform.platform()}


# --------------------------------------------------------------------------------------
# Metrics from confusion counts. Cell order: [tn, fp, fn, tp] with Supported = 1.
# Undefined ratios (zero denominator) are NaN and counted as non-finite.
# --------------------------------------------------------------------------------------
def cells(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Per-row confusion cell index: 2*y + p -> 0 tn, 1 fp, 2 fn, 3 tp."""
    return 2 * y.astype(np.int64) + p.astype(np.int64)


def counts_from_preds(y, p) -> np.ndarray:
    return np.bincount(cells(np.asarray(y), np.asarray(p)), minlength=4).astype(np.float64)


def cluster_counts(cluster_idx: np.ndarray, y: np.ndarray, p: np.ndarray, n_clusters: int) -> np.ndarray:
    """(n_clusters, 4) confusion counts per cluster."""
    flat = cluster_idx.astype(np.int64) * 4 + cells(y, p)
    return np.bincount(flat, minlength=n_clusters * 4).reshape(n_clusters, 4).astype(np.float64)


def _div(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    out = np.full(np.broadcast(a, b).shape, np.nan)
    np.divide(a, b, out=out, where=(b != 0))
    return out


def metrics_from_counts(c: np.ndarray) -> dict:
    c = np.asarray(c, dtype=np.float64)
    tn, fp, fn, tp = c[..., 0], c[..., 1], c[..., 2], c[..., 3]
    n = tn + fp + fn + tp
    acc = _div(tp + tn, n)
    rec1 = _div(tp, tp + fn)
    rec0 = _div(tn, tn + fp)
    prec1 = _div(tp, tp + fp)
    prec0 = _div(tn, tn + fn)
    f1_1 = _div(2 * tp, 2 * tp + fp + fn)
    f1_0 = _div(2 * tn, 2 * tn + fn + fp)
    pe = _div((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp), n * n)
    kappa = _div(acc - pe, 1.0 - pe)
    ba = (rec0 + rec1) / 2.0
    return {
        "accuracy": acc, "balanced_accuracy": ba, "cohen_kappa": kappa,
        "macro_precision": (prec0 + prec1) / 2.0, "macro_recall": ba, "macro_f1": (f1_0 + f1_1) / 2.0,
        "precision_not_supported": prec0, "recall_not_supported": rec0, "f1_not_supported": f1_0,
        "precision_supported": prec1, "recall_supported": rec1, "f1_supported": f1_1,
    }


def metric_block(c: np.ndarray) -> dict:
    m = {k: float(v) for k, v in metrics_from_counts(c).items()}
    tn, fp, fn, tp = (int(round(x)) for x in c)
    m["n"] = tn + fp + fn + tp
    m["support_not_supported"] = tn + fp
    m["support_supported"] = fn + tp
    m["confusion_matrix"] = {"rows_gold_cols_pred_order": list(LABELS), "matrix": [[tn, fp], [fn, tp]]}
    return m


# --------------------------------------------------------------------------------------
# Resampling engines (all vectorised over replicates, processed in fixed chunks)
# --------------------------------------------------------------------------------------
def stratified_multiplicities(rng: np.random.Generator, strata: list, n_clusters: int, nrep: int) -> np.ndarray:
    """(nrep, n_clusters) multiplicities; within each stratum m_k clusters drawn with replacement
    from that stratum's m_k clusters. Draw order: strata in list order."""
    W = np.zeros(nrep * n_clusters, dtype=np.float64)
    base = (np.arange(nrep, dtype=np.int64) * n_clusters)[:, None]
    for idx in strata:
        m = len(idx)
        draws = rng.integers(0, m, size=(nrep, m))
        flat = (base + idx[draws]).ravel()
        W += np.bincount(flat, minlength=nrep * n_clusters)
    return W.reshape(nrep, n_clusters)


def bootstrap_counts(C: np.ndarray, strata: list, B: int, seed: int, chunk: int = CHUNK):
    """C: (K, S, 4) per-cluster counts for S series. Returns (B, S, 4) replicate counts.
    The same multiplicity vector is applied to every series (pairing + cross-judge jointness)."""
    K, S, _ = C.shape
    Cf = C.reshape(K, S * 4)
    rng = np.random.default_rng(seed)
    out = np.empty((B, S, 4), dtype=np.float64)
    done = 0
    while done < B:
        nrep = min(chunk, B - done)
        W = stratified_multiplicities(rng, strata, K, nrep)
        out[done:done + nrep] = (W @ Cf).reshape(nrep, S, 4)
        done += nrep
    return out


def permutation_counts(Cv: np.ndarray, Cf: np.ndarray, B: int, seed: int, chunk: int = CHUNK):
    """Cv, Cf: (K, J, 4). Each cluster swapped with prob 1/2, independently; the same swap
    vector is used for all J series in a replicate. Yields (A*, F*) each (nrep, J, 4):
    A* = Cv + s*(Cf-Cv) (the 'vanilla-labelled' system), F* = Cf - s*(Cf-Cv)."""
    K, J, _ = Cv.shape
    D = (Cf - Cv).reshape(K, J * 4)
    Vtot = Cv.sum(axis=0)  # (J,4)
    Ftot = Cf.sum(axis=0)
    rng = np.random.default_rng(seed)
    done = 0
    while done < B:
        nrep = min(chunk, B - done)
        s = rng.integers(0, 2, size=(nrep, K)).astype(np.float64)
        shift = (s @ D).reshape(nrep, J, 4)
        yield Vtot[None] + shift, Ftot[None] - shift
        done += nrep


def perm_pvalue(null_abs_count_ge: int, B: int) -> float:
    return (1.0 + null_abs_count_ge) / (1.0 + B)


def permutation_test(Cv, Cf, metrics, B, seed, chunk=CHUNK):
    """Returns per metric: observed deltas (J,), p-values (J,), exceed counts (J,), nonfinite (J,)."""
    obs = {m: metrics_from_counts(Cf.sum(0))[m] - metrics_from_counts(Cv.sum(0))[m] for m in metrics}
    ge = {m: np.zeros(Cv.shape[1], dtype=np.int64) for m in metrics}
    nonfinite = {m: np.zeros(Cv.shape[1], dtype=np.int64) for m in metrics}
    near_tie = {m: np.zeros(Cv.shape[1], dtype=np.int64) for m in metrics}
    for A, F in permutation_counts(Cv, Cf, B, seed, chunk):
        mA, mF = metrics_from_counts(A), metrics_from_counts(F)
        for m in metrics:
            d = mF[m] - mA[m]  # (nrep, J)
            fin = np.isfinite(d)
            nonfinite[m] += (~fin).sum(axis=0)
            ad = np.abs(d)
            thr = np.abs(obs[m])[None]
            ge[m] += (fin & (ad >= thr - TIE_EPS)).sum(axis=0)
            near_tie[m] += (fin & (np.abs(ad - thr) <= TIE_EPS)).sum(axis=0)
    return {m: {"observed_delta": obs[m], "p_value": np.array([perm_pvalue(g, B) for g in ge[m]]),
                "count_abs_ge": ge[m], "nonfinite_replicates": nonfinite[m],
                "replicates_within_tie_eps": near_tie[m], "B": B, "seed": seed} for m in metrics}


def holm(pvals) -> tuple[np.ndarray, np.ndarray]:
    """Holm step-down adjusted p-values and reject decisions at ALPHA (original order)."""
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    order = np.argsort(p, kind="mergesort")
    adj_sorted = np.empty(m)
    running = 0.0
    for i, j in enumerate(order):
        running = max(running, min(1.0, (m - i) * p[j]))
        adj_sorted[i] = running
    adj = np.empty(m)
    adj[order] = adj_sorted
    return adj, adj <= ALPHA


def clustered_mcnemar(cluster_idx, y, pv, pf, n_clusters) -> dict:
    """Durkalski et al. (2003): X2 = (sum b_k - sum c_k)^2 / sum (b_k - c_k)^2, df = 1.
    b_k: vanilla correct & FAJC wrong; c_k: vanilla wrong & FAJC correct."""
    cv = pv == y
    cf = pf == y
    b = np.bincount(cluster_idx, weights=(cv & ~cf).astype(float), minlength=n_clusters)
    c = np.bincount(cluster_idx, weights=(~cv & cf).astype(float), minlength=n_clusters)
    num = (b.sum() - c.sum()) ** 2
    den = float(((b - c) ** 2).sum())
    x2 = num / den if den > 0 else float("nan")
    p = float(stats.chi2.sf(x2, 1)) if den > 0 else float("nan")
    return {"b_total": int(b.sum()), "c_total": int(c.sum()), "clusters_with_discordance": int(((b + c) > 0).sum()),
            "statistic": float(x2), "df": 1, "p_value": p, "n_clusters": int(n_clusters)}


def exact_mcnemar(y, pv, pf) -> dict:
    cv = pv == y
    cf = pf == y
    b = int((cv & ~cf).sum())
    c = int((~cv & cf).sum())
    n = b + c
    p = 1.0 if n == 0 else float(min(1.0, 2.0 * stats.binom.cdf(min(b, c), n, 0.5)))
    return {"b": b, "c": c, "n_discordant": n, "p_value": p,
            "note": "diagnostic only; assumes independent sentences, violated by query clustering"}


def effective_n(cluster_idx, d, n_clusters) -> dict:
    """Design effect of the mean paired correctness difference d_i (cluster-robust vs iid)."""
    n = len(d)
    dbar = d.mean()
    s2 = d.var(ddof=1)
    v_iid = s2 / n if n > 1 else float("nan")
    r = np.bincount(cluster_idx, weights=d - dbar, minlength=n_clusters)
    v_cl = n_clusters / (n_clusters - 1) * float((r ** 2).sum()) / n ** 2
    deff = v_cl / v_iid if v_iid > 0 else float("nan")
    sizes = np.bincount(cluster_idx, minlength=n_clusters)
    return {"n_rows": n, "n_clusters": int(n_clusters), "mean_cluster_size": float(sizes.mean()),
            "max_cluster_size": int(sizes.max()), "kish_size_n_eff": float(sizes.sum() ** 2 / (sizes ** 2).sum()),
            "deff_paired_accuracy_difference": float(deff),
            "n_eff_paired_accuracy_difference": float(n / deff) if deff and np.isfinite(deff) and deff > 0 else float("nan")}


def percentile_ci(x: np.ndarray) -> tuple[float, float, int]:
    x = np.asarray(x, dtype=np.float64)
    fin = np.isfinite(x)
    nf = int((~fin).sum())
    if fin.sum() == 0:
        return float("nan"), float("nan"), nf
    lo, hi = np.percentile(x[fin], CI_PERCENTILES)  # numpy default 'linear'
    return float(lo), float(hi), nf


# --------------------------------------------------------------------------------------
# Real-data loading and identity table (used by --preflight and --run)
# --------------------------------------------------------------------------------------
class Checks:
    def __init__(self):
        self.items = []

    def add(self, name, ok, detail=None):
        self.items.append({"check": name, "status": "PASS" if ok else "FAIL",
                           **({"detail": detail} if detail is not None else {})})
        return ok

    @property
    def failed(self):
        return [c for c in self.items if c["status"] == "FAIL"]


def _norm_lang(x):
    return str(x).strip().upper()


def _read_jsonl(path: Path) -> list:
    out = []
    with open(path, "r", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if line.strip():
                out.append(json.loads(line))
    return out


def _key_from_record(r) -> tuple | None:
    """(language, query_id, sentence_id) with strict typing; None if malformed."""
    lang, qid, sid = r.get("language"), r.get("query_id"), r.get("sentence_id")
    if not isinstance(lang, str) or not isinstance(qid, str) or type(sid) is not int:
        return None
    return (_norm_lang(lang), qid, sid)


def build_identity(ck: Checks) -> tuple[pd.DataFrame, dict]:
    """Validate every input and return the identity table (long: judge x 1352) + structural facts.
    Raises RuntimeError at the end if any check failed (fail closed)."""
    facts = {}
    # ---------- hashes and audit statuses ----------
    for name, path, exp in [("canonical", CANONICAL, CANONICAL_SHA256), ("assignments", ASSIGN, ASSIGN_SHA256),
                            ("routing", ROUTING, ROUTING_SHA256)]:
        h = sha256_file(path)
        ck.add(f"sha256_{name}_matches_contract", h == exp, h)
    for name, path, exp in [("contract_json", CONTRACT_JSON, CONTRACT_JSON_SHA256), ("contract_md", CONTRACT_MD, CONTRACT_MD_SHA256)]:
        h = sha256_file(path)
        ck.add(f"sha256_{name}_matches_erratum", h == exp, h)
    contract = json.loads(CONTRACT_JSON.read_text(encoding="utf-8"))
    ck.add("contract_status_frozen", contract.get("status") == "FROZEN")
    ck.add("contract_rule_is_REPLACE_V1", contract["9_final_fajc_prediction"]["rule_id"] == "REPLACE_V1")
    ck.add("contract_ci_settings_match_locked", contract["14_confidence_intervals"]["replicates"] == B_CONTRACT
           and contract["14_confidence_intervals"]["seed"] == BOOT_SEED and contract["14_confidence_intervals"]["alpha"] == ALPHA)
    ck.add("contract_perm_settings_match_locked", contract["15_paired_tests"]["permutations"] == B_CONTRACT
           and contract["15_paired_tests"]["seed"] == PERM_SEED)
    ck.add("contract_expected_counts_match_locked",
           contract["1_dataset_and_gold"]["expected_gold_counts"] == EXPECTED_GOLD_COUNTS
           and contract["8_routing_source"]["expected_route_counts"] == EXPECTED_ROUTES
           and {int(k): v for k, v in contract["4_folds"]["expected_rows_per_fold"].items()} == EXPECTED_ROWS_PER_FOLD
           and {int(k): v for k, v in contract["8_routing_source"]["frozen_thresholds"].items()} == FROZEN_THRESHOLDS)
    rm = json.loads(ROUTING_MANIFEST.read_text(encoding="utf-8"))
    ck.add("routing_manifest_status", rm.get("status") == ROUTING_MANIFEST_STATUS, rm.get("status"))
    ra = json.loads(ROUTING_AUDIT.read_text(encoding="utf-8"))
    ck.add("routing_audit_pass_0_problems", ra.get("status") == "PASS" and len(ra.get("problems", [None])) == 0)
    na = json.loads(NLI_AUDIT.read_text(encoding="utf-8"))
    ck.add("nli_feature_audit_pass_0_failed_0_problems", na.get("status") == "PASS" and na.get("checks_failed") == 0
           and len(na.get("problems", [None])) == 0)
    for route, path in [("ANI", ANI_AUDIT), ("CON", CON_AUDIT)]:
        a = json.loads(path.read_text(encoding="utf-8"))
        ck.add(f"{route}_verifier_audit_pass_0_failed_0_problems", a.get("status") == "PASS" and a.get("checks_failed") == 0
               and len(a.get("problems", [None])) == 0)
        ck.add(f"{route}_audit_instruction_sha_matches_contract", a.get("prompt_instruction_sha256") == SPEC[route]["instr_sha"])

    # ---------- canonical ----------
    can = pd.read_parquet(CANONICAL, columns=["language", "query_id", "sentence_id", GOLD_COL, FINE_COL])
    ck.add("canonical_rows_1352", len(can) == N_SENT, len(can))
    ck.add("canonical_query_id_is_string", all(isinstance(x, str) for x in can["query_id"]))
    ck.add("canonical_sentence_id_integer_dtype", pd.api.types.is_integer_dtype(can["sentence_id"]), str(can["sentence_id"].dtype))
    lang_raw = can["language"].astype(str)
    ck.add("canonical_language_already_normalised", bool((lang_raw == lang_raw.map(_norm_lang)).all()))
    can = can.assign(language=lang_raw.map(_norm_lang), query_id=can["query_id"].astype(object),
                     sentence_id=can["sentence_id"].astype(np.int64))
    keys = list(zip(can.language, can.query_id, can.sentence_id))
    ck.add("canonical_sentence_key_unique", len(set(keys)) == N_SENT)
    gold_vals = Counter(can[GOLD_COL].tolist())
    ck.add("gold_value_set_and_counts_match_contract", dict(gold_vals) == EXPECTED_GOLD_COUNTS, dict(gold_vals))
    ck.add("fine_grained_no_missing", bool(can[FINE_COL].notna().all()))
    facts["gold_counts"] = dict(gold_vals)

    # ---------- assignments ----------
    asg = pd.read_parquet(ASSIGN)
    ck.add("assignments_rows_750", len(asg) == N_QUERIES, len(asg))
    asg = asg.assign(language=asg["language"].astype(str).map(_norm_lang), query_id=asg["query_id"].astype(object))
    ck.add("assignments_query_unique", not asg.duplicated(["language", "query_id"]).any())
    ck.add("assignments_query_key_formula", bool((asg["query_key"] == asg["language"] + "::" + asg["query_id"]).all()))
    ck.add("assignments_fold_values", set(asg["outer_fold"].astype(int)) == set(FOLDS))
    qpf = asg.groupby("outer_fold").size().to_dict()
    ck.add("assignments_150_queries_per_fold", all(v == EXPECTED_QUERIES_PER_FOLD for v in qpf.values()), {int(k): int(v) for k, v in qpf.items()})
    ck.add("context_groups_736", asg["context_group_id"].nunique() == N_CONTEXT_GROUPS, int(asg["context_group_id"].nunique()))
    ck.add("context_group_within_single_fold", bool((asg.groupby("context_group_id")["outer_fold"].nunique() == 1).all()))
    cg_per_fold = asg.groupby("outer_fold")["context_group_id"].nunique().to_dict()
    facts["context_groups_per_fold"] = {int(k): int(v) for k, v in cg_per_fold.items()}
    facts["queries_per_fold"] = {int(k): int(v) for k, v in qpf.items()}

    df = can.merge(asg[["language", "query_id", "query_key", "context_group_id", "outer_fold", "n_sentence_rows"]],
                   on=["language", "query_id"], how="left", validate="many_to_one", indicator=True)
    ck.add("every_sentence_has_fold", bool((df["_merge"] == "both").all()))
    df = df.drop(columns="_merge")
    nrows_q = df.groupby("query_key").size()
    ck.add("assignment_n_sentence_rows_consistent",
           bool((df.drop_duplicates("query_key").set_index("query_key")["n_sentence_rows"].sort_index()
                 == nrows_q.sort_index()).all()))
    ck.add("all_750_queries_have_sentences", df["query_key"].nunique() == N_QUERIES)
    rpf = df.groupby("outer_fold").size().to_dict()
    ck.add("rows_per_fold_match_contract", {int(k): int(v) for k, v in rpf.items()} == EXPECTED_ROWS_PER_FOLD,
           {int(k): int(v) for k, v in rpf.items()})
    ck.add("query_cluster_within_single_fold", bool((df.groupby("query_key")["outer_fold"].nunique() == 1).all()))
    df["outer_fold"] = df["outer_fold"].astype(np.int64)
    df["context_group_id"] = df["context_group_id"].astype(np.int64)
    sizes = df.groupby("query_key").size()
    facts["query_cluster_size"] = {"min": int(sizes.min()), "max": int(sizes.max()), "mean": float(sizes.mean())}
    csz = df.groupby("context_group_id").size()
    facts["context_cluster_size"] = {"min": int(csz.min()), "max": int(csz.max()), "mean": float(csz.mean())}

    # ---------- routing ----------
    rt = pd.read_parquet(ROUTING)
    ck.add("routing_rows_1352", len(rt) == N_SENT, len(rt))
    ck.add("routing_query_id_is_string", all(isinstance(x, str) for x in rt["query_id"]))
    ck.add("routing_sentence_id_integer_dtype", pd.api.types.is_integer_dtype(rt["sentence_id"]))
    rt = rt.assign(language=rt["language"].astype(str).map(_norm_lang), query_id=rt["query_id"].astype(object),
                   sentence_id=rt["sentence_id"].astype(np.int64))
    ck.add("routing_key_unique", not rt.duplicated(["language", "query_id", "sentence_id"]).any())
    m = df.merge(rt[["language", "query_id", "sentence_id", "outer_fold", "query_key", "context_group_id",
                     "routing_decision", "p_ani", "p_con", "frozen_threshold"]],
                 on=["language", "query_id", "sentence_id"], how="outer", suffixes=("", "_rt"), indicator=True, validate="one_to_one")
    ck.add("routing_keys_equal_canonical_keys", bool((m["_merge"] == "both").all()),
           {"left_only": int((m["_merge"] == "left_only").sum()), "right_only": int((m["_merge"] == "right_only").sum())})
    m = m[m["_merge"] == "both"].drop(columns="_merge")
    ck.add("routing_fold_equals_split_fold", bool((m["outer_fold_rt"].astype(int) == m["outer_fold"]).all()))
    ck.add("routing_query_key_equals_split", bool((m["query_key_rt"] == m["query_key"]).all()))
    ck.add("routing_context_group_equals_split", bool((m["context_group_id_rt"].astype(str) == m["context_group_id"].astype(str)).all()))
    ck.add("routing_values_allowed", set(m["routing_decision"]) <= set(EXPECTED_ROUTES))
    rc = Counter(m["routing_decision"].tolist())
    ck.add("route_counts_match_contract", dict(rc) == EXPECTED_ROUTES, dict(rc))
    thr_ok = all(abs(t - FROZEN_THRESHOLDS[f]) < 1e-12 for f, t in zip(m["outer_fold"], m["frozen_threshold"]))
    ck.add("routing_thresholds_match_contract", thr_ok)
    recomputed = np.where(np.maximum(m["p_ani"], m["p_con"]) >= m["frozen_threshold"],
                          np.where(m["p_ani"] >= m["p_con"], "ANI", "CON"), "NONE")
    ck.add("routing_rule_recomputes_stored_decision", bool((recomputed == m["routing_decision"].to_numpy()).all()),
           int((recomputed != m["routing_decision"].to_numpy()).sum()))
    df = m.drop(columns=["outer_fold_rt", "query_key_rt", "context_group_id_rt", "p_ani", "p_con", "frozen_threshold"])
    df = df.rename(columns={"routing_decision": "route"})
    facts["route_counts_by_fold"] = {int(f): dict(Counter(g["route"])) for f, g in df.groupby("outer_fold")}
    key_index = {k: i for i, k in enumerate(zip(df.language, df.query_id, df.sentence_id))}
    fold_of = dict(zip(key_index.keys(), df["outer_fold"].tolist()))
    route_of = dict(zip(key_index.keys(), df["route"].tolist()))
    qk_of = dict(zip(key_index.keys(), df["query_key"].tolist()))
    cg_of = dict(zip(key_index.keys(), df["context_group_id"].astype(str).tolist()))

    # ---------- baseline ----------
    facts["baseline"] = {}
    base_pred = {}
    base_pm = {}
    for j, meta in JUDGES.items():
        recs_by_key = {}
        fstats = {}
        for k in FOLDS:
            path = BASELINE_DIR / j / f"outer_fold_{k}.jsonl"
            R = _read_jsonl(path)
            types = Counter(r.get("record_type") for r in R)
            ck.add(f"baseline_{j}_fold{k}_record_types_known",
                   set(types) <= {BASELINE_SUCCESS_TYPE} | BASELINE_NONPRED_TYPES, dict(types))
            n_succ = 0
            for r in R:
                if r.get("record_type") != BASELINE_SUCCESS_TYPE:
                    continue
                if j == "local_qwen3_8b" and r.get("status") != "success":
                    continue
                n_succ += 1
                key = _key_from_record(r)
                if key is None:
                    ck.add(f"baseline_{j}_fold{k}_key_types_valid", False, {"query_id": repr(r.get("query_id")), "sentence_id": repr(r.get("sentence_id"))})
                    continue
                recs_by_key.setdefault(key, []).append((k, r))
            fstats[k] = {"records": len(R), "success_records": n_succ, "record_types": dict(types)}
        dup = [kk for kk, v in recs_by_key.items() if len(v) > 1]
        unexpected = [kk for kk in recs_by_key if kk not in key_index]
        missing = [kk for kk in key_index if kk not in recs_by_key]
        ck.add(f"baseline_{j}_no_duplicate_success", not dup, len(dup))
        ck.add(f"baseline_{j}_no_unexpected_key", not unexpected, len(unexpected))
        ck.add(f"baseline_{j}_no_missing_key", not missing, len(missing))
        bad_field = bad_fold = bad_verdict = bad_status = 0
        pm = set()
        preds = {}
        for kk, lst in recs_by_key.items():
            k, r = lst[0]
            if r.get("prompt_version") != BASELINE_PROMPT_VERSION or r.get("seed") != BASELINE_SEED or type(r.get("seed")) is not int \
                    or r.get("provider") != meta["provider"] or r.get("model") != meta["model"] or r.get("judge_id") != j:
                bad_field += 1
            if type(r.get("outer_fold")) is not int or r.get("outer_fold") != k or fold_of.get(kk, k) != k:
                bad_fold += 1
            if r.get("verdict") not in LABEL_TO_INT:
                bad_verdict += 1
            if "status" in r and r.get("status") != "success":
                bad_status += 1
            pm.add((r.get("provider"), r.get("model")))
            preds[kk] = r.get("verdict")
        ck.add(f"baseline_{j}_required_fields", bad_field == 0, bad_field)
        ck.add(f"baseline_{j}_fold_consistent_file_record_split", bad_fold == 0, bad_fold)
        ck.add(f"baseline_{j}_verdict_values_allowed", bad_verdict == 0, bad_verdict)
        ck.add(f"baseline_{j}_no_success_with_non_success_status", bad_status == 0, bad_status)
        ck.add(f"baseline_{j}_single_provider_model", len(pm) == 1, sorted(map(str, pm)))
        base_pred[j] = preds
        base_pm[j] = pm
        facts["baseline"][j] = {"per_fold": fstats, "unique_success_keys": len(recs_by_key)}

    # ---------- specialists ----------
    facts["specialists"] = {}
    spec_pred = {}
    for j, meta in JUDGES.items():
        spec_pred[j] = {}
        facts["specialists"][j] = {}
        for route, sp in SPEC.items():
            path = VERIFIER_DIR / j / sp["file"]
            R = _read_jsonl(path)
            types = Counter((r.get("record_type"), r.get("status")) for r in R)
            ck.add(f"spec_{j}_{route}_record_types_known",
                   {t for t, _ in types} <= {SPEC_SUCCESS_TYPE} | SPEC_NONPRED_TYPES, {f"{a}|{b}": v for (a, b), v in types.items()})
            by_key = {}
            for r in R:
                if not (r.get("record_type") == SPEC_SUCCESS_TYPE and r.get("status") == "success"):
                    continue
                key = _key_from_record(r)
                if key is None:
                    ck.add(f"spec_{j}_{route}_key_types_valid", False)
                    continue
                by_key.setdefault(key, []).append(r)
            routed = {kk for kk, rr in route_of.items() if rr == route}
            dup = [kk for kk, v in by_key.items() if len(v) > 1]
            unexpected = [kk for kk in by_key if kk not in routed]
            missing = [kk for kk in routed if kk not in by_key]
            ck.add(f"spec_{j}_{route}_no_duplicate_success", not dup, len(dup))
            ck.add(f"spec_{j}_{route}_no_unexpected_key", not unexpected, len(unexpected))
            ck.add(f"spec_{j}_{route}_no_missing_routed_key", not missing, len(missing))
            ck.add(f"spec_{j}_{route}_success_count_{sp['expected']}", len(by_key) == sp["expected"], len(by_key))
            bad = Counter()
            for kk, lst in by_key.items():
                r = lst[0]
                if r.get("prompt_version") != sp["prompt_version"]:
                    bad["prompt_version"] += 1
                if r.get("schema_version") != SPEC_SCHEMA:
                    bad["schema_version"] += 1
                if r.get("verifier") != sp["verifier"] or r.get("routing_decision") != route:
                    bad["verifier_or_route"] += 1
                if r.get("judge_id") != j:
                    bad["judge_id"] += 1
                if (r.get("provider"), r.get("model")) != (meta["provider"], meta["model"]) or {(r.get("provider"), r.get("model"))} != base_pm[j]:
                    bad["same_judge_provider_model"] += 1
                if type(r.get("outer_evaluation_fold")) is not int or r.get("outer_evaluation_fold") != fold_of.get(kk):
                    bad["fold"] += 1
                if r.get("query_key") != qk_of.get(kk) or str(r.get("context_group_id")) != cg_of.get(kk):
                    bad["cluster_ids"] += 1
                if r.get("verdict") not in LABEL_TO_INT:
                    bad["verdict_value"] += 1
                inp = r.get("input") if isinstance(r.get("input"), dict) else {}
                si = inp.get("system_instruction")
                if not isinstance(si, str) or hashlib.sha256(si.encode("utf-8")).hexdigest() != sp["instr_sha"]:
                    bad["instruction_sha256"] += 1
            for field in ["prompt_version", "schema_version", "verifier_or_route", "judge_id", "same_judge_provider_model",
                          "fold", "cluster_ids", "verdict_value", "instruction_sha256"]:
                ck.add(f"spec_{j}_{route}_{field}", bad[field] == 0, bad[field])
            for kk, lst in by_key.items():
                spec_pred[j][kk] = lst[0]["verdict"]
            facts["specialists"][j][route] = {"records": len(R), "success_records": len(by_key),
                                              "record_types": {f"{a}|{b}": v for (a, b), v in types.items()}}

    # ---------- identity table ----------
    rows = []
    base_cols = df[["outer_fold", "language", "query_id", "sentence_id", "query_key", "context_group_id", "route",
                    GOLD_COL, FINE_COL]].reset_index(drop=True)
    for j in JUDGES:
        t = base_cols.copy()
        t.insert(0, "judge_id", j)
        ks = list(zip(t.language, t.query_id, t.sentence_id))
        t["vanilla_verdict"] = [base_pred[j].get(kk) for kk in ks]
        t["specialist_verdict"] = [spec_pred[j].get(kk) if route_of[kk] != "NONE" else None for kk in ks]
        # REPLACE_V1
        t["fajc_verdict"] = np.where(t["route"] == "NONE", t["vanilla_verdict"], t["specialist_verdict"])
        rows.append(t)
    idt = pd.concat(rows, ignore_index=True)
    ck.add("identity_rows_3x1352", len(idt) == 3 * N_SENT, len(idt))
    ck.add("identity_key_unique", not idt.duplicated(["judge_id", "outer_fold", "language", "query_id", "sentence_id"]).any())
    ck.add("identity_no_missing_vanilla", bool(idt["vanilla_verdict"].notna().all()))
    ck.add("identity_routed_rows_have_specialist", bool(idt.loc[idt.route != "NONE", "specialist_verdict"].notna().all()))
    ck.add("identity_none_rows_have_no_specialist", bool(idt.loc[idt.route == "NONE", "specialist_verdict"].isna().all()))
    ck.add("identity_final_values_allowed", set(idt["fajc_verdict"]) <= set(LABEL_TO_INT))
    ck.add("identity_none_final_equals_vanilla", bool((idt.loc[idt.route == "NONE", "fajc_verdict"] == idt.loc[idt.route == "NONE", "vanilla_verdict"]).all()))
    ck.add("identity_routed_final_equals_specialist", bool((idt.loc[idt.route != "NONE", "fajc_verdict"] == idt.loc[idt.route != "NONE", "specialist_verdict"]).all()))
    ck.add("identity_specialist_rows_per_judge_587",
           all((g.route != "NONE").sum() == EXPECTED_ROUTES["ANI"] + EXPECTED_ROUTES["CON"] for _, g in idt.groupby("judge_id")))
    idt = idt.sort_values(["judge_id", "outer_fold", "language", "query_id", "sentence_id"], kind="mergesort").reset_index(drop=True)
    facts["identity_table_sha256"] = identity_hash(idt)
    facts["identity_columns"] = list(idt.columns)
    return idt, facts


def identity_hash(idt: pd.DataFrame) -> str:
    buf = io.StringIO()
    idt.to_csv(buf, index=False, lineterminator="\n", na_rep="<NA>")
    return hashlib.sha256(buf.getvalue().encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------------------
# Analysis on an identity table (real or synthetic). Pure function of the table.
# --------------------------------------------------------------------------------------
def prepare_arrays(idt: pd.DataFrame, judges) -> dict:
    """Arrays aligned on the common 1352-row order (sorted fold, language, query_id, sentence_id)."""
    ref = idt[idt.judge_id == judges[0]].sort_values(["outer_fold", "language", "query_id", "sentence_id"], kind="mergesort")
    keycols = ["outer_fold", "language", "query_id", "sentence_id"]
    keyref = ref[keycols].reset_index(drop=True)
    y = ref[GOLD_COL].map(LABEL_TO_INT).to_numpy(np.int64)
    fold = ref["outer_fold"].to_numpy(np.int64)
    qkeys = pd.Index(sorted(set(zip(ref.outer_fold, ref.query_key))))
    q_idx = qkeys.get_indexer(list(zip(ref.outer_fold, ref.query_key)))
    ckeys = pd.Index(sorted(set(zip(ref.outer_fold, ref.context_group_id.astype(str)))))
    c_idx = ckeys.get_indexer(list(zip(ref.outer_fold, ref.context_group_id.astype(str))))
    if (q_idx < 0).any() or (c_idx < 0).any():
        raise RuntimeError("cluster index failure")
    pv, pf = {}, {}
    for j in judges:
        t = idt[idt.judge_id == j].sort_values(keycols, kind="mergesort").reset_index(drop=True)
        if not t[keycols].equals(keyref) or not (t[GOLD_COL].map(LABEL_TO_INT).to_numpy() == y).all():
            raise RuntimeError(f"row alignment failure for judge {j}")
        pv[j] = t["vanilla_verdict"].map(LABEL_TO_INT).to_numpy(np.int64)
        pf[j] = t["fajc_verdict"].map(LABEL_TO_INT).to_numpy(np.int64)
    return {"judges": list(judges), "y": y, "fold": fold, "q_idx": q_idx, "q_fold": np.array([f for f, _ in qkeys]),
            "c_idx": c_idx, "c_fold": np.array([f for f, _ in ckeys]), "nq": len(qkeys), "nc": len(ckeys),
            "pv": pv, "pf": pf, "route": ref["route"].to_numpy(), "language": ref["language"].to_numpy(),
            "fine": ref[FINE_COL].to_numpy()}


def strata_from(cluster_fold: np.ndarray) -> list:
    return [np.flatnonzero(cluster_fold == f) for f in sorted(set(cluster_fold.tolist()))]


def stacked_cluster_counts(A, idx_key, nclu_key):
    """(K, 2J, 4): series order [j0 vanilla, j0 fajc, j1 vanilla, ...]."""
    out = []
    for j in A["judges"]:
        out.append(cluster_counts(A[idx_key], A["y"], A["pv"][j], A[nclu_key]))
        out.append(cluster_counts(A[idx_key], A["y"], A["pf"][j], A[nclu_key]))
    return np.stack(out, axis=1)


def bootstrap_summary(A, cluster: str, B: int, seed: int, metrics=METRIC_NAMES) -> dict:
    idx_key, n_key, fold_key = ("q_idx", "nq", "q_fold") if cluster == "query" else ("c_idx", "nc", "c_fold")
    C = stacked_cluster_counts(A, idx_key, n_key)
    reps = bootstrap_counts(C, strata_from(A[fold_key]), B, seed)
    J = len(A["judges"])
    M = metrics_from_counts(reps)  # each (B, 2J)
    res = {"B": B, "seed": seed, "cluster_unit": cluster, "stratified_by_fold": True, "per_judge": {}}
    deltas_ba = []
    for ji, j in enumerate(A["judges"]):
        rj = {}
        for m in metrics:
            v, f = M[m][:, 2 * ji], M[m][:, 2 * ji + 1]
            d = f - v
            lo_v, hi_v, nf_v = percentile_ci(v)
            lo_f, hi_f, nf_f = percentile_ci(f)
            lo_d, hi_d, nf_d = percentile_ci(d)
            rj[m] = {"vanilla_ci": [lo_v, hi_v], "fajc_ci": [lo_f, hi_f], "delta_ci": [lo_d, hi_d],
                     "nonfinite": {"vanilla": nf_v, "fajc": nf_f, "delta": nf_d}}
            if m == PRIMARY:
                deltas_ba.append(d)
        res["per_judge"][j] = rj
    mean_d = np.mean(np.stack(deltas_ba, axis=1), axis=1)
    lo, hi, nf = percentile_ci(mean_d)
    res["cross_judge_mean_delta_ba"] = {"ci": [lo, hi], "nonfinite": nf,
                                        "label": "DESCRIPTIVE ONLY: joint cluster bootstrap, same resampled clusters for all judges"}
    return res


def permutation_summary(A, cluster: str, B: int, seed: int, metrics=TESTED_METRICS) -> dict:
    idx_key, n_key = ("q_idx", "nq") if cluster == "query" else ("c_idx", "nc")
    Cv = np.stack([cluster_counts(A[idx_key], A["y"], A["pv"][j], A[n_key]) for j in A["judges"]], axis=1)
    Cf = np.stack([cluster_counts(A[idx_key], A["y"], A["pf"][j], A[n_key]) for j in A["judges"]], axis=1)
    pt = permutation_test(Cv, Cf, metrics, B, seed)
    res = {"B": B, "seed": seed, "cluster_unit": cluster, "per_metric": {}}
    for m in metrics:
        r = pt[m]
        entry = {"per_judge": {}}
        adj, rej = holm(r["p_value"])
        for ji, j in enumerate(A["judges"]):
            entry["per_judge"][j] = {"observed_delta": float(r["observed_delta"][ji]), "p_value": float(r["p_value"][ji]),
                                     "count_abs_ge": int(r["count_abs_ge"][ji]),
                                     "nonfinite_replicates": int(r["nonfinite_replicates"][ji]),
                                     "replicates_within_tie_eps": int(r["replicates_within_tie_eps"][ji]),
                                     "holm_adjusted_p": float(adj[ji]), "holm_reject_at_0.05": bool(rej[ji])}
        res["per_metric"][m] = entry
    return res


def point_analysis(A) -> dict:
    y, fold = A["y"], A["fold"]
    out = {"per_judge": {}}
    for j in A["judges"]:
        pv, pf = A["pv"][j], A["pf"][j]
        pooled = {s: metric_block(counts_from_preds(y, p)) for s, p in (("vanilla", pv), ("fajc", pf))}
        pooled["delta_fajc_minus_vanilla"] = {m: pooled["fajc"][m] - pooled["vanilla"][m] for m in METRIC_NAMES}
        per_fold = {}
        for f in FOLDS:
            sel = fold == f
            per_fold[str(f)] = {s: metric_block(counts_from_preds(y[sel], p[sel])) for s, p in (("vanilla", pv), ("fajc", pf))}
            per_fold[str(f)]["delta_fajc_minus_vanilla"] = {m: per_fold[str(f)]["fajc"][m] - per_fold[str(f)]["vanilla"][m] for m in METRIC_NAMES}
        fold_mean = {s: {m: float(np.mean([per_fold[str(f)][s][m] for f in FOLDS])) for m in METRIC_NAMES}
                     for s in ("vanilla", "fajc", "delta_fajc_minus_vanilla")}
        subgroups = {}
        for name, arr in (("route", A["route"]), ("language", A["language"]), ("fine_grained", A["fine"])):
            subgroups[name] = {}
            for g in sorted(set(arr.tolist())):
                sel = arr == g
                subgroups[name][str(g)] = {
                    "n": int(sel.sum()),
                    "vanilla": {k: v for k, v in metric_block(counts_from_preds(y[sel], pv[sel])).items()},
                    "fajc": {k: v for k, v in metric_block(counts_from_preds(y[sel], pf[sel])).items()},
                    "p_pred_supported_vanilla": float(pv[sel].mean()), "p_pred_supported_fajc": float(pf[sel].mean()),
                }
        cv, cf = pv == y, pf == y
        out["per_judge"][j] = {
            "pooled": pooled, "per_fold": per_fold, "unweighted_fold_mean": fold_mean,
            "subgroups_descriptive": subgroups,
            "verdict_changes": int((pv != pf).sum()),
            "correctness_transitions": {"correct_to_wrong": int((cv & ~cf).sum()), "wrong_to_correct": int((~cv & cf).sum()),
                                        "both_correct": int((cv & cf).sum()), "both_wrong": int((~cv & ~cf).sum())},
            "clustered_mcnemar_query": clustered_mcnemar(A["q_idx"], y, pv, pf, A["nq"]),
            "clustered_mcnemar_context_group": clustered_mcnemar(A["c_idx"], y, pv, pf, A["nc"]),
            "exact_mcnemar_sentence_diagnostic": exact_mcnemar(y, pv, pf),
            "effective_n_query": effective_n(A["q_idx"], cf.astype(float) - cv.astype(float), A["nq"]),
            "effective_n_context_group": effective_n(A["c_idx"], cf.astype(float) - cv.astype(float), A["nc"]),
        }
    out["cluster_counts"] = {"query_clusters": int(A["nq"]), "context_group_clusters": int(A["nc"]),
                             "query_clusters_per_fold": {str(f): int((A["q_fold"] == f).sum()) for f in FOLDS},
                             "context_groups_per_fold": {str(f): int((A["c_fold"] == f).sum()) for f in FOLDS}}
    return out


def full_analysis(A, B, boot_seed, perm_seed, include_context_bootstrap_all_metrics=True) -> dict:
    t0 = time.perf_counter()
    res = {
        "bootstrap_query": bootstrap_summary(A, "query", B, boot_seed),
        "bootstrap_context_group": bootstrap_summary(A, "context", B, boot_seed,
                                                     metrics=METRIC_NAMES if include_context_bootstrap_all_metrics else (PRIMARY,)),
        "permutation_query": permutation_summary(A, "query", B, perm_seed),
        "permutation_context_group": permutation_summary(A, "context", B, perm_seed, metrics=(PRIMARY,)),
    }
    res["seconds"] = time.perf_counter() - t0
    return res


def stability_quantities(r: dict, judges) -> dict:
    """Flatten the stochastic outputs of one analysis run into {name: value}."""
    q = {}
    for m, e in r["permutation_query"]["per_metric"].items():
        for j in judges:
            q[f"p_perm_query/{m}/{j}"] = e["per_judge"][j]["p_value"]
            q[f"holm_adj_query/{m}/{j}"] = e["per_judge"][j]["holm_adjusted_p"]
    for j in judges:
        q[f"p_perm_context/{PRIMARY}/{j}"] = r["permutation_context_group"]["per_metric"][PRIMARY]["per_judge"][j]["p_value"]
    for key, name in (("bootstrap_query", "query"), ("bootstrap_context_group", "context")):
        for j in judges:
            for m, e in r[key]["per_judge"][j].items():
                if name == "context" and m != PRIMARY:
                    continue
                for s in ("vanilla_ci", "fajc_ci", "delta_ci"):
                    q[f"ci_{name}/{m}/{j}/{s}/lo"] = e[s][0]
                    q[f"ci_{name}/{m}/{j}/{s}/hi"] = e[s][1]
        q[f"ci_{name}/cross_judge_mean_delta_ba/lo"] = r[key]["cross_judge_mean_delta_ba"]["ci"][0]
        q[f"ci_{name}/cross_judge_mean_delta_ba/hi"] = r[key]["cross_judge_mean_delta_ba"]["ci"][1]
    return q


def holm_decisions(r: dict, judges) -> dict:
    return {f"{m}/{j}": r["permutation_query"]["per_metric"][m]["per_judge"][j]["holm_reject_at_0.05"]
            for m in TESTED_METRICS for j in judges}


def stability_study(A, contract_run: dict, large_run: dict | None, extra_runs: list) -> dict:
    judges = A["judges"]
    base_q = stability_quantities(contract_run, judges)
    base_h = holm_decisions(contract_run, judges)
    vals = {k: [] for k in base_q}
    for r in extra_runs:
        q = stability_quantities(r, judges)
        for k in vals:
            vals[k].append(q[k])
    summary = {}
    for k, v in vals.items():
        v = np.asarray(v, dtype=float)
        entry = {"contract_seed_value": base_q[k], "extra_seed_values": v.tolist(),
                 "min": float(np.nanmin(v)), "max": float(np.nanmax(v)), "mean": float(np.nanmean(v)),
                 "sd_across_seeds": float(np.nanstd(v, ddof=1))}
        if k.startswith("p_perm"):
            p = base_q[k]
            entry["binomial_mc_se_at_B_contract"] = float(math.sqrt(max(p, 1 / (B_CONTRACT + 1)) * (1 - p) / B_CONTRACT))
        if large_run is not None:
            entry["B_large_value"] = stability_quantities(large_run, judges)[k]
        summary[k] = entry
    decision_changes = []
    for i, r in enumerate(extra_runs):
        h = holm_decisions(r, judges)
        for k in base_h:
            if h[k] != base_h[k]:
                decision_changes.append({"seed_index": i, "boot_seed": EXTRA_BOOT_SEEDS[i], "perm_seed": EXTRA_PERM_SEEDS[i],
                                         "family_judge": k, "contract_decision": base_h[k], "this_seed_decision": h[k]})
    large_changes = []
    if large_run is not None:
        h = holm_decisions(large_run, judges)
        large_changes = [{"family_judge": k, "contract_decision": base_h[k], "B_large_decision": h[k]} for k in base_h if h[k] != base_h[k]]
    return {"extra_boot_seeds": list(EXTRA_BOOT_SEEDS), "extra_perm_seeds": list(EXTRA_PERM_SEEDS), "B_extra": B_CONTRACT,
            "quantities": summary, "holm_decision_changes_extra_seeds": decision_changes,
            "holm_decision_changes_B_large": large_changes,
            "any_holm_decision_change": bool(decision_changes or large_changes),
            "note": "No seed or result is selected by significance; all pre-declared seeds are reported."}


# --------------------------------------------------------------------------------------
# Synthetic data (self-test and timing)
# --------------------------------------------------------------------------------------
def synthetic_identity(seed=7, n_rows=N_SENT, n_clusters=N_QUERIES, n_folds=5, n_ctx_merge=14, judges=JUDGE_ORDER) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sizes = np.ones(n_clusters, dtype=int)
    extra = n_rows - n_clusters
    weights = rng.pareto(1.5, n_clusters) + 0.05
    add = rng.multinomial(extra, weights / weights.sum())
    sizes += np.minimum(add, 37)
    while sizes.sum() < n_rows:  # re-add trimmed rows
        i = rng.integers(n_clusters)
        if sizes[i] < 38:
            sizes[i] += 1
    folds = np.repeat(np.arange(n_folds), n_clusters // n_folds)
    rng.shuffle(folds)
    ctx = np.arange(n_clusters)
    # merge n_ctx_merge pairs of same-fold clusters into one context group
    merged = 0
    for f in range(n_folds):
        ids = np.flatnonzero(folds == f)
        for a, b in zip(ids[0:2 * (n_ctx_merge // n_folds + 1):2], ids[1:2 * (n_ctx_merge // n_folds + 1):2]):
            if merged < n_ctx_merge:
                ctx[b] = ctx[a]
                merged += 1
    rows = []
    langs = np.array(["DE", "EN", "ES", "FR", "HI"])
    for k in range(n_clusters):
        lang = langs[k % 5]
        qid = f"{1000 + k}#0"
        cl_eff = rng.normal(0, 0.8)
        for s in range(sizes[k]):
            gold = rng.random() < 0.73
            route = rng.choice(["ANI", "CON", "NONE"], p=[0.3, 0.13, 0.57])
            rows.append({"outer_fold": int(folds[k]), "language": lang, "query_id": qid, "sentence_id": s,
                         "query_key": f"{lang}::{qid}", "context_group_id": str(ctx[k]), "route": route,
                         GOLD_COL: "Supported" if gold else "Not Supported",
                         FINE_COL: rng.choice(["Direct paraphrase", "Contradiction", "Adds new information"]),
                         "_eff": cl_eff})
    base = pd.DataFrame(rows)
    out = []
    for ji, j in enumerate(judges):
        t = base.copy()
        g = (t[GOLD_COL] == "Supported").to_numpy()
        acc_v = 1 / (1 + np.exp(-(0.8 + 0.2 * ji + t["_eff"].to_numpy())))
        acc_f = 1 / (1 + np.exp(-(1.0 + 0.2 * ji + t["_eff"].to_numpy())))
        cv = rng.random(len(t)) < acc_v
        cf_spec = rng.random(len(t)) < acc_f
        pv = np.where(cv, g, ~g)
        ps = np.where(cf_spec, g, ~g)
        lab = lambda b: np.where(b, "Supported", "Not Supported")
        t.insert(0, "judge_id", j)
        t["vanilla_verdict"] = lab(pv)
        t["specialist_verdict"] = np.where(t["route"] == "NONE", None, lab(ps))
        t["fajc_verdict"] = np.where(t["route"] == "NONE", t["vanilla_verdict"], t["specialist_verdict"])
        out.append(t.drop(columns="_eff"))
    return pd.concat(out, ignore_index=True)


# --------------------------------------------------------------------------------------
# --selftest
# --------------------------------------------------------------------------------------
def selftest(timing=True) -> dict:
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score,
                                 precision_recall_fscore_support, f1_score, precision_score, recall_score)
    rep = {"mode": "selftest", "created_utc": utc_now(), "uses_real_data": False, "tests": []}
    T = rep["tests"]

    def t(name, ok, detail=None):
        T.append({"test": name, "status": "PASS" if ok else "FAIL", **({"detail": detail} if detail is not None else {})})

    rng = np.random.default_rng(123)
    # 1. metrics vs sklearn on many random datasets incl. imbalanced
    worst = 0.0
    for trial in range(200):
        n = int(rng.integers(20, 400))
        pi = rng.uniform(0.05, 0.95)
        y = (rng.random(n) < pi).astype(int)
        q = rng.uniform(0.05, 0.95)
        p = np.where(rng.random(n) < q, y, 1 - y)
        if len(set(y)) < 2 or len(set(p)) < 2:
            continue
        M = metrics_from_counts(counts_from_preds(y, p))
        P, R, F, S = precision_recall_fscore_support(y, p, labels=[0, 1], zero_division=np.nan)
        ref = {"accuracy": accuracy_score(y, p), "balanced_accuracy": balanced_accuracy_score(y, p),
               "cohen_kappa": cohen_kappa_score(y, p), "macro_f1": f1_score(y, p, average="macro"),
               "macro_precision": precision_score(y, p, average="macro"), "macro_recall": recall_score(y, p, average="macro"),
               "precision_not_supported": P[0], "recall_not_supported": R[0], "f1_not_supported": F[0],
               "precision_supported": P[1], "recall_supported": R[1], "f1_supported": F[1]}
        for k, v in ref.items():
            worst = max(worst, abs(float(M[k]) - float(v)))
        c = counts_from_preds(y, p)
        if not (c[0] + c[1] == S[0] and c[2] + c[3] == S[1]):
            worst = max(worst, 1.0)
    t("metrics_match_sklearn_200_random_datasets", worst <= 1e-12, {"max_abs_diff": worst})

    # 1b. degenerate: no predicted Not Supported -> precision_not_supported NaN (declared convention)
    M = metrics_from_counts(counts_from_preds(np.array([0, 1, 1]), np.array([1, 1, 1])))
    t("undefined_precision_is_nan", np.isnan(M["precision_not_supported"]) and M["f1_not_supported"] == 0.0)

    # synthetic real-size data
    idt = synthetic_identity()
    A = prepare_arrays(idt, list(JUDGE_ORDER))
    sizes = np.bincount(A["q_idx"])
    t("synthetic_shape", len(A["y"]) == N_SENT and A["nq"] == N_QUERIES and A["nc"] == N_CONTEXT_GROUPS
      and len(set(A["fold"])) == 5 and sizes.min() == 1 and sizes.max() > 10,
      {"rows": len(A["y"]), "query_clusters": A["nq"], "context_groups": A["nc"], "cluster_size_min": int(sizes.min()),
       "cluster_size_max": int(sizes.max())})

    # 2. identity resample reproduces point estimates with unequal cluster sizes
    C = stacked_cluster_counts(A, "q_idx", "nq")
    W1 = np.ones((1, A["nq"]))
    rep_counts = (W1 @ C.reshape(A["nq"], -1)).reshape(1, -1, 4)
    worst = 0.0
    for ji, j in enumerate(A["judges"]):
        for si, p in enumerate((A["pv"][j], A["pf"][j])):
            Mi = metrics_from_counts(rep_counts[0, 2 * ji + si])
            Mp = metrics_from_counts(counts_from_preds(A["y"], p))
            worst = max(worst, max(abs(float(Mi[k]) - float(Mp[k])) for k in METRIC_NAMES))
    t("identity_resample_reproduces_point_estimates", worst == 0.0, {"max_abs_diff": worst})
    # 2b. denominators are resampled row totals: arbitrary multiplicities == expanded-row computation (sklearn)
    Wr = stratified_multiplicities(np.random.default_rng(5), strata_from(A["q_fold"]), A["nq"], 3)
    worst = 0.0
    for b in range(3):
        rowmult = Wr[b][A["q_idx"]].astype(int)
        ye = np.repeat(A["y"], rowmult)
        j = A["judges"][0]
        pe = np.repeat(A["pf"][j], rowmult)
        Mb = metrics_from_counts((Wr[b:b + 1] @ C.reshape(A["nq"], -1)).reshape(-1, 4)[1])
        refs = {"accuracy": accuracy_score(ye, pe), "balanced_accuracy": balanced_accuracy_score(ye, pe),
                "cohen_kappa": cohen_kappa_score(ye, pe), "macro_f1": f1_score(ye, pe, average="macro")}
        worst = max(worst, max(abs(float(Mb[k]) - v) for k, v in refs.items()))
        n_rows_b = int(rowmult.sum())
        acc_wrong = float(((ye == pe).sum()) / Wr[b].sum())  # the defective cluster-count denominator
    t("resampled_metrics_equal_expanded_row_sklearn", worst <= 1e-12, {"max_abs_diff": worst})
    t("row_total_denominator_differs_from_cluster_count_denominator", n_rows_b != int(Wr[-1].sum()),
      {"rows_in_replicate": n_rows_b, "clusters_in_replicate": int(Wr[-1].sum()), "accuracy_with_wrong_denominator": acc_wrong})

    # 3. fold-stratified resampling keeps per-fold cluster counts fixed; clusters stay in their fold
    strata = strata_from(A["q_fold"])
    W = stratified_multiplicities(np.random.default_rng(9), strata, A["nq"], 500)
    ok = all(np.all(W[:, idx].sum(axis=1) == len(idx)) for idx in strata) and W.sum(axis=1).tolist() == [A["nq"]] * 500
    t("fold_stratified_cluster_counts_fixed", ok, {"per_fold_clusters": [len(i) for i in strata]})
    strata_c = strata_from(A["c_fold"])
    Wc = stratified_multiplicities(np.random.default_rng(9), strata_c, A["nc"], 200)
    t("fold_stratified_context_counts_fixed", all(np.all(Wc[:, idx].sum(axis=1) == len(idx)) for idx in strata_c))
    t("query_clusters_nested_in_folds", all(len(set(A["fold"][A["q_idx"] == k])) == 1 for k in range(A["nq"])))
    t("context_clusters_nested_in_folds", all(len(set(A["fold"][A["c_idx"] == k])) == 1 for k in range(A["nc"])))
    # bootstrap mean multiplicity ~ 1 (unbiased resampling)
    t("bootstrap_mean_multiplicity_close_to_1", abs(W.mean() - 1.0) < 0.01, float(W.mean()))

    # 4. determinism
    r1 = bootstrap_counts(C, strata, 300, 42, chunk=100)
    r2 = bootstrap_counts(C, strata, 300, 42, chunk=100)
    t("bootstrap_deterministic_given_seed", bool(np.array_equal(r1, r2)))
    ra = bootstrap_counts(C, strata, 100, 42, chunk=100)
    rb = bootstrap_counts(C, strata, 300, 42, chunk=100)
    t("bootstrap_prefix_property_when_B_multiple_of_chunk", bool(np.array_equal(ra, rb[:100])))

    # 5. permutation p-value formula, hand example
    obs = 0.10
    null = np.array([0.05, -0.12, 0.10, -0.02, 0.30, 0.0, -0.10 + 1e-15, 0.099])
    ge = int((np.abs(null) >= abs(obs) - TIE_EPS).sum())  # 0.12, 0.10, 0.30, 0.1(-eps) -> 4
    t("perm_pvalue_formula_hand_example", ge == 4 and abs(perm_pvalue(ge, len(null)) - 5 / 9) < 1e-15,
      {"count": ge, "p": perm_pvalue(ge, len(null)), "expected": 5 / 9})

    # 6. full swap exchanges systems; zero swap = observed
    Cv = np.stack([cluster_counts(A["q_idx"], A["y"], A["pv"][j], A["nq"]) for j in A["judges"]], axis=1)
    Cf = np.stack([cluster_counts(A["q_idx"], A["y"], A["pf"][j], A["nq"]) for j in A["judges"]], axis=1)
    D = (Cf - Cv).reshape(A["nq"], -1)
    s1 = np.ones((1, A["nq"]))
    s0 = np.zeros((1, A["nq"]))
    Astar1 = Cv.sum(0) + (s1 @ D).reshape(-1, 4)
    Fstar1 = Cf.sum(0) - (s1 @ D).reshape(-1, 4)
    Astar0 = Cv.sum(0) + (s0 @ D).reshape(-1, 4)
    t("full_swap_exchanges_systems", np.array_equal(Astar1, Cf.sum(0)) and np.array_equal(Fstar1, Cv.sum(0)))
    t("zero_swap_is_observed", np.array_equal(Astar0, Cv.sum(0)))
    # row-level check of a random partial swap vs explicit swapping of prediction vectors
    s = np.random.default_rng(3).integers(0, 2, A["nq"])
    j = A["judges"][1]
    rows_sw = s[A["q_idx"]].astype(bool)
    pa = np.where(rows_sw, A["pf"][j], A["pv"][j])
    pb = np.where(rows_sw, A["pv"][j], A["pf"][j])
    Ast = Cv.sum(0)[1] + (s[None].astype(float) @ D).reshape(-1, 4)[1]
    t("partial_swap_matches_explicit_row_swap", np.array_equal(Ast, counts_from_preds(A["y"], pa))
      and np.array_equal(Cf.sum(0)[1] - (s[None].astype(float) @ D).reshape(-1, 4)[1], counts_from_preds(A["y"], pb)))
    # identical systems -> p = 1 exactly
    pt = permutation_test(Cv, Cv.copy(), TESTED_METRICS, 200, 1)
    t("identical_systems_give_p_equal_1", all(np.all(pt[m]["p_value"] == 1.0) for m in TESTED_METRICS))
    # permutation null calibration (exchangeable synthetic null; descriptive sanity)
    rngn = np.random.default_rng(11)
    pvals = []
    for rep_i in range(60):
        y = A["y"]
        cl = rngn.normal(0, 1, A["nq"])[A["q_idx"]]
        pr = 1 / (1 + np.exp(-(1 + cl)))
        a = np.where(rngn.random(len(y)) < pr, y, 1 - y)
        b = np.where(rngn.random(len(y)) < pr, y, 1 - y)
        cva = cluster_counts(A["q_idx"], y, a, A["nq"])[:, None]
        cfb = cluster_counts(A["q_idx"], y, b, A["nq"])[:, None]
        pvals.append(float(permutation_test(cva, cfb, (PRIMARY,), 400, 100 + rep_i)[PRIMARY]["p_value"][0]))
    frac = float(np.mean(np.array(pvals) <= 0.05))
    t("permutation_null_rejection_rate_sane", frac <= 0.2, {"rejection_rate_at_0.05_of_60_null_datasets": frac,
                                                             "ks_uniform_p": float(stats.kstest(pvals, "uniform").pvalue)})

    # 7. Holm hand-worked examples
    ex = [([0.01, 0.04, 0.03], [0.03, 0.06, 0.06], [True, False, False]),
          ([0.005, 0.02, 0.04], [0.015, 0.04, 0.04], [True, True, True]),
          ([0.04, 0.001, 0.03], [0.06, 0.003, 0.06], [False, True, False]),
          ([0.5, 0.6, 0.9], [1.0, 1.0, 1.0], [False, False, False])]
    ok = True
    for p, e_adj, e_rej in ex:
        adj, rej = holm(p)
        ok &= bool(np.allclose(adj, e_adj, atol=1e-15, rtol=0) and rej.tolist() == e_rej)
    t("holm_hand_worked_examples", ok)
    try:
        from statsmodels.stats.multitest import multipletests  # optional cross-check only
        pr = np.random.default_rng(4).random((50, 3))
        ok2 = all(np.allclose(holm(r)[0], multipletests(r, method="holm")[1]) for r in pr)
        t("holm_matches_statsmodels_optional", ok2)
    except Exception:
        T.append({"test": "holm_matches_statsmodels_optional", "status": "SKIPPED", "detail": "statsmodels not installed"})

    # 8. clustered McNemar hand example: b=[2,0,1,3], c=[0,1,1,0] -> X2 = (6-2)^2/(4+1+0+9) = 16/14
    b_k, c_k = [2, 0, 1, 3], [0, 1, 1, 0]
    yy, va, fa, cid = [], [], [], []
    for k, (bb, cc) in enumerate(zip(b_k, c_k)):
        for _ in range(bb):
            yy.append(1); va.append(1); fa.append(0); cid.append(k)  # vanilla correct, fajc wrong
        for _ in range(cc):
            yy.append(0); va.append(1); fa.append(0); cid.append(k)  # vanilla wrong, fajc correct
        yy.append(1); va.append(1); fa.append(1); cid.append(k)  # concordant row
    cm = clustered_mcnemar(np.array(cid), np.array(yy), np.array(va), np.array(fa), 4)
    t("clustered_mcnemar_hand_example", abs(cm["statistic"] - 16 / 14) < 1e-12 and abs(cm["p_value"] - stats.chi2.sf(16 / 14, 1)) < 1e-15,
      {"statistic": cm["statistic"], "expected": 16 / 14, "p_value": cm["p_value"]})
    # 9. exact McNemar vs scipy binomtest
    em = exact_mcnemar(np.array(yy), np.array(va), np.array(fa))
    t("exact_mcnemar_matches_binomtest", em["b"] == 6 and em["c"] == 2
      and abs(em["p_value"] - stats.binomtest(2, 8, 0.5).pvalue) < 1e-12, em)

    # 10. bootstrap CI sanity: percentile CI contains point estimate on synthetic data; prefix property ok
    bs = bootstrap_summary(A, "query", 500, 42)
    pa_ = point_analysis(A)
    inside = all(bs["per_judge"][j][PRIMARY]["delta_ci"][0] <= pa_["per_judge"][j]["pooled"]["delta_fajc_minus_vanilla"][PRIMARY]
                 <= bs["per_judge"][j][PRIMARY]["delta_ci"][1] for j in A["judges"])
    t("bootstrap_ci_contains_point_estimate_synthetic", inside)
    t("none_route_rows_have_zero_paired_difference",
      all(np.array_equal(A["pv"][j][A["route"] == "NONE"], A["pf"][j][A["route"] == "NONE"]) for j in A["judges"]))

    # 10b. --run code path end-to-end on synthetic data (small B), incl. stability study + JSON serialisation
    cr = full_analysis(A, 200, 1, 2)
    lg = full_analysis(A, 400, 1, 2)
    ex = [full_analysis(A, 200, EXTRA_BOOT_SEEDS[i], EXTRA_PERM_SEEDS[i]) for i in range(3)]
    sst = stability_study(A, cr, lg, ex)
    first_q = next(iter(sst["quantities"].values()))
    try:
        json.dumps({"point": pa_, "cr": cr, "stab": sst}, default=_json_default, allow_nan=True)
        ser_ok = True
    except Exception:
        ser_ok = False
    t("run_path_end_to_end_synthetic", ser_ok and len(first_q["extra_seed_values"]) == 3 and "B_large_value" in first_q
      and isinstance(sst["any_holm_decision_change"], bool),
      {"n_stability_quantities": len(sst["quantities"])})
    # B_large prefix: first chunk of a 2-chunk run equals a 1-chunk run (same seed)
    C1 = bootstrap_counts(C, strata, 100, BOOT_SEED, chunk=100)
    C2 = bootstrap_counts(C, strata, 200, BOOT_SEED, chunk=100)
    t("large_B_run_extends_contract_run", bool(np.array_equal(C1, C2[:100])))

    # 11. compare machinery on synthetic outputs
    t("compare_logic_synthetic", *(_selftest_compare(A)))

    # 12. freeze guard refuses on missing/mismatched manifest
    ok_missing = not freeze_ok(OUT_DIR / "__nonexistent_manifest__.json")[0]
    t("freeze_guard_refuses_missing_manifest", ok_missing)

    # 13. write guard
    try:
        _safe_out(ROOT / "should_not_write.json")
        t("write_guard_refuses_outside_dir", False)
    except PermissionError:
        t("write_guard_refuses_outside_dir", True)

    # 14. timing at real size
    if timing:
        rep["timing"] = measure_timing(A)
    rep["n_tests"] = len(T)
    rep["n_failed"] = sum(1 for x in T if x["status"] == "FAIL")
    rep["status"] = "PASS" if rep["n_failed"] == 0 else "FAIL"
    return rep


def measure_timing(A) -> dict:
    out = {"data": {"rows": int(len(A["y"])), "query_clusters": int(A["nq"]), "context_groups": int(A["nc"]),
                    "folds": 5, "judges": len(A["judges"])}, "chunk": CHUNK}
    for B in (B_CONTRACT, B_LARGE):
        tracemalloc.start()
        t0 = time.perf_counter()
        full_analysis(A, B, BOOT_SEED, PERM_SEED)
        sec = time.perf_counter() - t0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        out[f"B_{B}"] = {"seconds_full_analysis": round(sec, 2), "peak_traced_memory_mb": round(peak / 2 ** 20, 1)}
    t10 = out[f"B_{B_CONTRACT}"]["seconds_full_analysis"]
    t100 = out[f"B_{B_LARGE}"]["seconds_full_analysis"]
    out["estimated_total_run_seconds"] = round(t10 * (1 + len(EXTRA_BOOT_SEEDS)) + t100, 1)
    out["note"] = ("full_analysis = query-cluster bootstrap (all metrics), context-group bootstrap (all metrics), "
                   "query-cluster permutation (4 metrics), context-group permutation (BA), 3 judges jointly; "
                   "tracemalloc adds overhead, so seconds are conservative")
    return out


# --------------------------------------------------------------------------------------
# --compare
# --------------------------------------------------------------------------------------
SYS_ALIASES = {"vanilla": {"vanilla", "baseline"}, "fajc": {"fajc", "fajc_rag", "replace_v1"},
               "delta": {"delta", "diff", "difference", "paired_difference", "delta_fajc_minus_vanilla", "fajc_minus_vanilla"}}
MET_ALIASES = {
    "accuracy": {"accuracy", "acc"}, "balanced_accuracy": {"balanced_accuracy", "ba"}, "cohen_kappa": {"cohen_kappa", "kappa"},
    "macro_f1": {"macro_f1", "f1_macro"}, "macro_precision": {"macro_precision", "precision_macro"},
    "macro_recall": {"macro_recall", "recall_macro"},
}
CI_LO = {"ci_low", "ci_lower", "lower", "low", "lo", "ci_lo", "ci95_low", "ci_95_low"}
CI_HI = {"ci_high", "ci_upper", "upper", "high", "hi", "ci_hi", "ci95_high", "ci_95_high"}
P_ALIASES = {"p", "p_value", "pvalue", "p_perm", "permutation_p", "p_permutation"}
PADJ_ALIASES = {"holm_p", "p_holm", "holm_adjusted_p", "p_adjusted", "adjusted_p", "p_adj", "holm_p_value"}
EXCLUDE_FOR_POINT = {"ci", "bootstrap", "per_fold", "fold", "folds", "subgroup", "subgroups", "route", "language", "context_group_id",
                     "sensitivity", "by_route", "by_language", "by_fold"}


def flatten(obj, path=()):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from flatten(v, path + (str(k),))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from flatten(v, path + (f"[{i}]",))
    else:
        yield path, obj


def _toks(path):
    return [p.lower() for p in path]


def _decimals(v) -> int | None:
    if isinstance(v, bool) or not isinstance(v, float):
        return None
    s = repr(v)
    if "e" in s or "E" in s:
        return None
    d = len(s.split(".")[1]) if "." in s else 0
    return d if d < 15 else None


def point_tol(ref_value) -> float:
    d = _decimals(ref_value)
    return 1e-12 if d is None else 0.5 * 10 ** (-d) + 1e-12


def find_candidates(flat, required: list[set], forbid: set = frozenset(), last_in: set | None = None):
    out = []
    for path, val in flat:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            continue
        tk = _toks(path)
        if forbid and any(any(f == t or (len(f) > 3 and f in t) for f in forbid) for t in tk):
            continue
        if last_in is not None and tk[-1] not in last_in:
            continue
        if all(any(t in grp for t in tk) for grp in required):
            out.append((path, val))
    return out


def compare_item(mine: float, cands: list, kind: str, tol: dict) -> dict:
    if not cands:
        return {"status": "NOT_FOUND", "mine": mine}
    vals = {float(v) for _, v in cands}
    if len(vals) > 1:
        return {"status": "INCONCLUSIVE", "reason": "ambiguous_match", "mine": mine, "candidates": [list(p) for p, _ in cands][:10]}
    path, ref = cands[0]
    ref = float(ref)
    item = {"mine": mine, "reference": ref, "reference_path": list(path), "abs_diff": abs(mine - ref) if np.isfinite(mine) else None}
    if not (np.isfinite(mine) and np.isfinite(ref)):
        item["status"] = "PASS" if (np.isnan(mine) and np.isnan(ref)) else "FAIL"
        return item
    if kind == "count":
        item["status"] = "PASS" if mine == ref else "FAIL"
    elif kind == "point":
        tl = point_tol(cands[0][1])
        item["tolerance"] = tl
        item["status"] = "PASS" if abs(mine - ref) <= tl else "FAIL"
    elif kind in ("ci", "pvalue"):
        p_tol, f_tol = tol["pass"], tol["fail"]
        item["tolerance_pass"], item["tolerance_fail"] = p_tol, f_tol
        d = abs(mine - ref)
        item["status"] = "PASS" if d <= p_tol else ("FAIL" if d > f_tol else "INCONCLUSIVE")
    return item


def mc_tol_ci(sd_seed: float) -> dict:
    return {"pass": max(4 * math.sqrt(2) * sd_seed, 1e-9), "fail": max(8 * math.sqrt(2) * sd_seed, 1e-9)}


def mc_tol_p(p_mine: float, B_mine: int, B_ref: int) -> dict:
    def se(p, B):
        p = min(max(p, 1 / (B + 1)), 1 - 1 / (B + 1))
        return math.sqrt(p * (1 - p) / B)
    s = math.sqrt(se(p_mine, B_mine) ** 2 + se(p_mine, B_ref) ** 2)
    return {"pass": max(4 * s, 1e-12), "fail": max(8 * s, 1e-12)}


def build_comparands(run: dict) -> list:
    """List of (id, component, kind, mine, matcher-spec, tol)."""
    C = []
    pt = run["point"]["per_judge"]
    cr = run["contract_replication"]
    stab = run.get("stability", {}).get("quantities", {})
    for j in pt:
        for sysname, key in (("vanilla", "vanilla"), ("fajc", "fajc"), ("delta", "delta_fajc_minus_vanilla")):
            for m in MET_ALIASES:
                C.append((f"pooled/{j}/{sysname}/{m}", "pooled_point_metrics", "point", pt[j]["pooled"][key][m],
                          {"required": [{j}, SYS_ALIASES[sysname], MET_ALIASES[m]], "forbid": EXCLUDE_FOR_POINT | CI_LO | CI_HI,
                           "files": ["per_judge_metrics.json", "statistical_tests.json"]}, None))
            if sysname != "delta":
                for cnt in ("n", "support_supported", "support_not_supported"):
                    C.append((f"pooled/{j}/{sysname}/{cnt}", "counts", "count", float(pt[j]["pooled"][key][cnt]),
                              {"required": [{j}, SYS_ALIASES[sysname], {cnt}], "forbid": EXCLUDE_FOR_POINT,
                               "files": ["per_judge_metrics.json"]}, None))
            for f in FOLDS:
                for m in MET_ALIASES:
                    C.append((f"fold/{j}/{f}/{sysname}/{m}", "fold_metrics", "point", pt[j]["per_fold"][str(f)][key][m],
                              {"required": [{j}, {str(f), f"fold_{f}", f"outer_fold_{f}"}, SYS_ALIASES[sysname], MET_ALIASES[m]],
                               "forbid": CI_LO | CI_HI, "files": ["fold_metrics.json"]}, None))
        for m in TESTED_METRICS:
            e = cr["permutation_query"]["per_metric"][m]["per_judge"][j]
            for k, aliases in (("p_value", P_ALIASES), ("holm_adjusted_p", PADJ_ALIASES)):
                C.append((f"perm/{j}/{m}/{k}", "permutation_tests", "pvalue", e[k],
                          {"required": [{j}, MET_ALIASES[m]], "last_in": aliases, "forbid": {"context_group_id", "context", "sensitivity", "mcnemar"},
                           "files": ["statistical_tests.json"]}, mc_tol_p(e[k], B_CONTRACT, B_CONTRACT)))
            bq = cr["bootstrap_query"]["per_judge"][j][m]["delta_ci"]
            for side, val, al in (("lo", bq[0], CI_LO), ("hi", bq[1], CI_HI)):
                sd = stab.get(f"ci_query/{m}/{j}/delta_ci/{side}", {}).get("sd_across_seeds", float("nan"))
                C.append((f"ci/{j}/{m}/delta/{side}", "bootstrap_cis", "ci", val,
                          {"required": [{j}, MET_ALIASES[m], SYS_ALIASES["delta"]], "last_in": al, "forbid": {"context_group_id", "context", "sensitivity"},
                           "files": ["statistical_tests.json", "per_judge_metrics.json"]}, mc_tol_ci(sd) if np.isfinite(sd) else None))
        cm = pt[j]["clustered_mcnemar_query"]
        C.append((f"mcnemar_clustered/{j}/statistic", "mcnemar", "point", cm["statistic"],
                  {"required": [{j}, {"durkalski", "clustered_mcnemar", "mcnemar_clustered", "cluster_mcnemar"}],
                   "last_in": {"statistic", "chi2", "x2", "chi_square"}, "files": ["statistical_tests.json"]}, None))
        C.append((f"mcnemar_clustered/{j}/p_value", "mcnemar", "point", cm["p_value"],
                  {"required": [{j}, {"durkalski", "clustered_mcnemar", "mcnemar_clustered", "cluster_mcnemar"}],
                   "last_in": P_ALIASES, "files": ["statistical_tests.json"]}, None))
        em = pt[j]["exact_mcnemar_sentence_diagnostic"]
        C.append((f"mcnemar_exact/{j}/p_value", "mcnemar", "point", em["p_value"],
                  {"required": [{j}, {"exact_mcnemar", "mcnemar_exact", "sentence_mcnemar", "exact"}],
                   "last_in": P_ALIASES, "files": ["statistical_tests.json"]}, None))
    return C


def compare(run: dict, ref_dir: Path, mapping: dict | None = None) -> dict:
    refs = {}
    for name in REFERENCE_OUTPUTS:
        p = ref_dir / name
        refs[name] = list(flatten(json.loads(p.read_text(encoding="utf-8")))) if p.exists() else []
    mapping = mapping or {}
    items = {}
    for cid, comp, kind, mine, spec, tol in build_comparands(run):
        mine = float(mine)
        if cid in mapping:
            fname, path = mapping[cid]["file"], tuple(mapping[cid]["path"])
            cands = [(pp, v) for pp, v in refs.get(fname, []) if pp == path]
        else:
            cands = []
            for fname in spec["files"]:
                cands += find_candidates(refs[fname], spec["required"], spec.get("forbid", set()), spec.get("last_in"))
        if kind in ("ci", "pvalue") and tol is None:
            r = compare_item(mine, cands, "point", {})
            if r.get("status") == "FAIL":
                r["status"] = "INCONCLUSIVE"
                r["reason"] = "no Monte Carlo tolerance available"
        else:
            r = compare_item(mine, cands, kind, tol or {})
        r["component"] = comp
        r["kind"] = kind
        items[cid] = r
    comps = {}
    for cid, r in items.items():
        comps.setdefault(r["component"], []).append(r["status"])
    verdicts = {}
    for comp, sts in comps.items():
        found = [s for s in sts if s != "NOT_FOUND"]
        if not found:
            v = "INCONCLUSIVE"
        elif "FAIL" in found:
            v = "FAIL"
        elif all(s == "PASS" for s in found):
            v = "PASS"
        else:
            v = "INCONCLUSIVE"
        verdicts[comp] = {"verdict": v, "counts": dict(Counter(sts))}
    # Holm decision agreement (uses matched adjusted p's)
    hd = []
    for j in run["point"]["per_judge"]:
        for m in TESTED_METRICS:
            r = items.get(f"perm/{j}/{m}/holm_adjusted_p")
            if r and "reference" in r:
                mine_rej = r["mine"] <= ALPHA
                ref_rej = r["reference"] <= ALPHA
                if mine_rej == ref_rej:
                    st = "PASS"
                else:
                    near = abs(r["mine"] - ALPHA) <= r.get("tolerance_pass", 0) or abs(r["reference"] - ALPHA) <= r.get("tolerance_pass", 0)
                    st = "INCONCLUSIVE" if near else "FAIL"
                hd.append({"family_judge": f"{m}/{j}", "mine_reject": mine_rej, "ref_reject": ref_rej, "status": st})
    hv = "INCONCLUSIVE" if not hd else ("FAIL" if any(h["status"] == "FAIL" for h in hd) else
                                         "PASS" if all(h["status"] == "PASS" for h in hd) else "INCONCLUSIVE")
    verdicts["holm_decisions"] = {"verdict": hv, "items": hd}
    overall = "FAIL" if any(v["verdict"] == "FAIL" for v in verdicts.values()) else (
        "PASS" if all(v["verdict"] == "PASS" for v in verdicts.values()) else "INCONCLUSIVE")
    return {"overall": overall, "components": verdicts, "items": items}


def _selftest_compare(A):
    """Run point + small resampling on synthetic data, build a differently-nested reference, check PASS then FAIL."""
    run = {"point": point_analysis(A), "contract_replication": full_analysis(A, 300, 1, 2, include_context_bootstrap_all_metrics=False)}
    run["stability"] = {"quantities": {}}
    for k in stability_quantities(run["contract_replication"], A["judges"]):
        run["stability"]["quantities"][k] = {"sd_across_seeds": 0.01}
    # fabricate reference files in an in-memory dict-of-files with a different layout
    pj, st, fm = {}, {}, {}
    for j in A["judges"]:
        p = run["point"]["per_judge"][j]
        pj[j] = {"vanilla": {m: p["pooled"]["vanilla"][m] for m in list(MET_ALIASES) + ["n", "support_supported", "support_not_supported"]},
                 "fajc": {m: p["pooled"]["fajc"][m] for m in list(MET_ALIASES) + ["n", "support_supported", "support_not_supported"]},
                 "delta": {m: round(p["pooled"]["delta_fajc_minus_vanilla"][m], 6) for m in MET_ALIASES}}
        fm[j] = {f"fold_{f}": {"vanilla": {m: p["per_fold"][str(f)]["vanilla"][m] for m in MET_ALIASES},
                               "fajc": {m: p["per_fold"][str(f)]["fajc"][m] for m in MET_ALIASES}} for f in FOLDS}
        st[j] = {}
        for m in TESTED_METRICS:
            e = run["contract_replication"]["permutation_query"]["per_metric"][m]["per_judge"][j]
            ci = run["contract_replication"]["bootstrap_query"]["per_judge"][j][m]["delta_ci"]
            st[j][m] = {"permutation": {"p_value": e["p_value"] + 0.001, "holm_adjusted_p": e["holm_adjusted_p"]},
                        "delta": {"ci_low": ci[0] + 0.005, "ci_high": ci[1]}}
        cmq = p["clustered_mcnemar_query"]
        st[j]["clustered_mcnemar"] = {"statistic": cmq["statistic"], "p_value": cmq["p_value"]}
        st[j]["exact_mcnemar"] = {"p_value": p["exact_mcnemar_sentence_diagnostic"]["p_value"]}
    files = {"per_judge_metrics.json": pj, "statistical_tests.json": st, "fold_metrics.json": fm}

    class _Dir:
        def __truediv__(self, name):
            return _MemPath(files.get(name))

    class _MemPath:
        def __init__(self, obj):
            self.obj = obj

        def exists(self):
            return self.obj is not None

        def read_text(self, encoding=None):
            return json.dumps(self.obj)

    res = compare(run, _Dir())
    ok1 = res["overall"] == "PASS"
    # perturb one point metric -> FAIL
    j0 = A["judges"][0]
    files["per_judge_metrics.json"][j0]["fajc"]["balanced_accuracy"] += 1e-6
    res2 = compare(run, _Dir())
    ok2 = res2["components"]["pooled_point_metrics"]["verdict"] == "FAIL"
    # perturb a CI far beyond MC tolerance -> FAIL
    files["statistical_tests.json"][j0]["accuracy"]["delta"]["ci_high"] += 0.5
    res3 = compare(run, _Dir())
    ok3 = res3["components"]["bootstrap_cis"]["verdict"] == "FAIL"
    return ok1 and ok2 and ok3, {"unperturbed": res["overall"], "unperturbed_components": {k: v["verdict"] for k, v in res["components"].items()},
                                 "point_perturbed_component": res2["components"]["pooled_point_metrics"]["verdict"],
                                 "ci_perturbed_component": res3["components"]["bootstrap_cis"]["verdict"]}


# --------------------------------------------------------------------------------------
# Freeze
# --------------------------------------------------------------------------------------
def source_inputs() -> dict:
    """Every input file read by build_identity() at --run time, plus the contract documents."""
    files = [CANONICAL, ASSIGN, ROUTING, ROUTING_MANIFEST, ROUTING_AUDIT, NLI_AUDIT, ANI_AUDIT, CON_AUDIT,
             CONTRACT_JSON, CONTRACT_MD, CONTRACT_ERRATUM]
    files += [BASELINE_DIR / j / f"outer_fold_{k}.jsonl" for j in JUDGES for k in FOLDS]
    files += [VERIFIER_DIR / j / SPEC[r]["file"] for j in JUDGES for r in SPEC]
    return {p.relative_to(ROOT).as_posix(): p for p in files}


def freeze_problems(path: Path = FREEZE_PATH, check_inputs: bool = True) -> list:
    """Hash-only verification. Parses JSON reports and manifests; never reads a data file's contents
    beyond hashing its bytes. Returns a list of problems (empty = verified)."""
    if not path.exists():
        return [f"freeze manifest missing: {path}"]
    man = json.loads(path.read_text(encoding="utf-8"))
    probs = []

    def chk(label, actual, expected):
        if actual is None or expected is None or actual != expected:
            probs.append(f"{label}: expected {expected}, found {actual}")

    h = lambda p: sha256_file(p) if p.exists() else None
    chk("script_sha256", h(SCRIPT_PATH), man.get("script_sha256"))
    chk("protocol_sha256", h(PROTOCOL_PATH), man.get("protocol_sha256"))
    chk("selftest_report_sha256", h(SELFTEST_PATH), man.get("selftest_report_sha256"))
    chk("preflight_report_sha256", h(PREFLIGHT_PATH), man.get("preflight_report_sha256"))
    chk("preflight_report_sha256 == frozen v1.0 value", man.get("preflight_report_sha256"), V10_PREFLIGHT_SHA256)
    chk("v1.0 freeze manifest sha256", h(V10_FREEZE_PATH), V10_FREEZE_SHA256)
    if SELFTEST_PATH.exists():
        st = json.loads(SELFTEST_PATH.read_text(encoding="utf-8"))
        chk("selftest status", st.get("status"), "PASS")
        chk("selftest produced by this script", st.get("script_sha256"), h(SCRIPT_PATH))
    if PREFLIGHT_PATH.exists():
        pf = json.loads(PREFLIGHT_PATH.read_text(encoding="utf-8"))
        chk("preflight status", pf.get("status"), "PASS")
        chk("preflight produced by frozen v1.0 script", pf.get("script_sha256"), V10_SCRIPT_SHA256)
        chk("identity hash: preflight vs v1.1 manifest", pf.get("structural_facts", {}).get("identity_table_sha256"),
            man.get("identity_table_sha256"))
    if V10_FREEZE_PATH.exists():
        v10 = json.loads(V10_FREEZE_PATH.read_text(encoding="utf-8"))
        chk("v1.0 manifest preflight hash anchor", v10.get("preflight_report_sha256"), V10_PREFLIGHT_SHA256)
        chk("v1.0 manifest identity hash anchor", v10.get("identity_table_sha256_from_preflight"), V10_IDENTITY_SHA256)
    chk("identity hash: v1.1 manifest vs frozen v1.0 value", man.get("identity_table_sha256"), V10_IDENTITY_SHA256)
    if check_inputs:
        recorded = man.get("source_input_sha256") or {}
        expected = source_inputs()
        if set(recorded) != set(expected):
            probs.append(f"source input set differs: missing={sorted(set(expected) - set(recorded))}, "
                         f"extra={sorted(set(recorded) - set(expected))}")
        for rel, p in expected.items():
            chk(f"source input {rel}", h(p), recorded.get(rel))
    return probs


def freeze_ok(path: Path = FREEZE_PATH) -> tuple[bool, str]:
    probs = freeze_problems(path)
    return (not probs), ("ok" if not probs else "; ".join(probs[:8]))


def do_freeze() -> dict:
    for p in (PROTOCOL_PATH, SELFTEST_PATH, PREFLIGHT_PATH, V10_FREEZE_PATH):
        if not p.exists():
            raise SystemExit(f"cannot freeze: {p.name} missing")
    st = json.loads(SELFTEST_PATH.read_text(encoding="utf-8"))
    pf = json.loads(PREFLIGHT_PATH.read_text(encoding="utf-8"))
    if st.get("status") != "PASS" or st.get("script_sha256") != sha256_file(SCRIPT_PATH):
        raise SystemExit("cannot freeze: v1.1 selftest not PASS or not produced by this script")
    if pf.get("status") != "PASS" or sha256_file(PREFLIGHT_PATH) != V10_PREFLIGHT_SHA256:
        raise SystemExit("cannot freeze: frozen v1.0 preflight report missing, not PASS, or altered")
    if pf["structural_facts"]["identity_table_sha256"] != V10_IDENTITY_SHA256:
        raise SystemExit("cannot freeze: preflight identity hash differs from the frozen v1.0 value")
    if sha256_file(V10_FREEZE_PATH) != V10_FREEZE_SHA256:
        raise SystemExit("cannot freeze: v1.0 freeze manifest altered")
    man = {
        "review_id": "INDEPENDENT_STATISTICAL_REVIEW_V1_1",
        "supersedes_for_execution": "INDEPENDENT_STATISTICAL_REVIEW_V1_0 (retained unchanged)",
        "frozen_utc": utc_now(),
        "script": SCRIPT_PATH.name, "script_sha256": sha256_file(SCRIPT_PATH),
        "protocol": PROTOCOL_PATH.name, "protocol_sha256": sha256_file(PROTOCOL_PATH),
        "selftest_report": SELFTEST_PATH.name, "selftest_report_sha256": sha256_file(SELFTEST_PATH),
        "preflight_report": PREFLIGHT_PATH.relative_to(ROOT).as_posix(), "preflight_report_sha256": sha256_file(PREFLIGHT_PATH),
        "identity_table_sha256": pf["structural_facts"]["identity_table_sha256"],
        "v1_0_anchors": {"script_sha256": V10_SCRIPT_SHA256, "freeze_manifest_sha256": V10_FREEZE_SHA256,
                         "preflight_report_sha256": V10_PREFLIGHT_SHA256, "identity_table_sha256": V10_IDENTITY_SHA256},
        "source_input_sha256": {rel: sha256_file(p) for rel, p in source_inputs().items()},
        "deviation_record": DEVIATION_RECORD.relative_to(ROOT).as_posix(),
        "deviation_record_sha256": sha256_file(DEVIATION_RECORD) if DEVIATION_RECORD.exists() else None,
        "environment": env_versions(),
        "statements": {
            "no_metric_computed_on_real_data": True,
            "no_prediction_vs_gold_comparison_on_real_data": True,
            "no_existing_evaluation_result_read": True,
            "structural_preflight_not_rerun_in_v1_1": True,
            "v1_1_preparation_read_no_label_values": "source inputs were hashed as raw bytes only; no data file was parsed",
            "statistics_unchanged_from_v1_0": "estimands, bootstrap, permutation, clustering, Holm, seeds, B, metric "
                                               "definitions and tolerances are byte-identical to v1.0",
            "prior_deviation": "PROCEDURAL_DEVIATION_001 (v1.0 preflight gold-label access), accepted by user",
        },
    }
    write_json(FREEZE_PATH, man)
    return man


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--selftest", action="store_true")
    g.add_argument("--preflight", action="store_true")
    g.add_argument("--run", action="store_true")
    g.add_argument("--compare", action="store_true")
    g.add_argument("--compare-schema", action="store_true")
    g.add_argument("--freeze", action="store_true")
    g.add_argument("--verify-freeze", action="store_true", help="hash-only freeze verification")
    ap.add_argument("--approved-by-user", action="store_true", help="required for --run and --compare")
    ap.add_argument("--skip-large", action="store_true", help="--run: skip the B=100,000 replication (recorded)")
    ap.add_argument("--mapping", type=str, default=None, help="--compare: optional JSON mapping file inside this directory")
    a = ap.parse_args(argv)

    if a.selftest:
        rep = selftest()
        rep["script_sha256"] = sha256_file(SCRIPT_PATH)
        rep["environment"] = env_versions()
        write_json(SELFTEST_PATH, rep)
        print(json.dumps({"status": rep["status"], "n_tests": rep["n_tests"], "n_failed": rep["n_failed"], "timing": rep.get("timing")}, indent=2))
        return 0 if rep["status"] == "PASS" else 1

    if a.preflight:
        raise SystemExit("REFUSED: v1.1 does not re-run the structural preflight (no further gold-label access); "
                         "it reuses the frozen v1.0 preflight report, locked by SHA-256.")
        ck = Checks()
        t0 = time.perf_counter()
        try:
            _, facts = build_identity(ck)
        except Exception as e:  # report and fail closed
            ck.add("preflight_completed_without_exception", False, f"{type(e).__name__}: {e}")
            facts = {}
        rep = {"mode": "preflight", "created_utc": utc_now(), "script_sha256": sha256_file(SCRIPT_PATH),
               "metrics_computed": False, "prediction_vs_gold_comparisons": False,
               "n_checks": len(ck.items), "n_failed": len(ck.failed), "status": "PASS" if not ck.failed else "FAIL",
               "checks": ck.items, "structural_facts": facts, "seconds": round(time.perf_counter() - t0, 2),
               "environment": env_versions()}
        write_json(PREFLIGHT_PATH, rep)
        print(json.dumps({"status": rep["status"], "n_checks": rep["n_checks"], "n_failed": rep["n_failed"],
                          "failed": ck.failed}, indent=2))
        return 0 if rep["status"] == "PASS" else 1

    if a.freeze:
        man = do_freeze()
        print(json.dumps(man, indent=2))
        return 0

    if a.verify_freeze:
        probs = freeze_problems()
        print(json.dumps({"freeze_verified": not probs, "n_problems": len(probs), "problems": probs}, indent=2))
        return 0 if not probs else 1

    ok, why = freeze_ok()
    if not ok:
        raise SystemExit(f"REFUSED: {why}")

    if not a.approved_by_user:
        raise SystemExit("REFUSED: --run/--compare/--compare-schema require --approved-by-user (user review of the frozen protocol)")

    if a.compare_schema:
        out = {}
        for name in REFERENCE_OUTPUTS:
            p = EVAL_DIR / name
            out[name] = [list(pp) for pp, _ in flatten(json.loads(p.read_text(encoding="utf-8")))] if p.exists() else None
        write_json(OUT_DIR / "reference_schema_paths_values_redacted.json", out)
        print("wrote key paths only (values redacted)")
        return 0

    if a.run:
        pf = json.loads(PREFLIGHT_PATH.read_text(encoding="utf-8"))
        ck = Checks()
        idt, facts = build_identity(ck)
        if ck.failed:
            raise SystemExit(f"REFUSED: integrity checks failed: {ck.failed}")
        man = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
        if not (facts["identity_table_sha256"] == pf["structural_facts"]["identity_table_sha256"]
                == man["identity_table_sha256"] == V10_IDENTITY_SHA256):
            raise SystemExit("REFUSED: rebuilt identity table differs from the frozen identity hash")
        A = prepare_arrays(idt, list(JUDGE_ORDER))
        started = utc_now()
        res = {"mode": "run", "started_utc": started, "script_sha256": sha256_file(SCRIPT_PATH),
               "freeze_manifest_sha256": sha256_file(FREEZE_PATH), "identity_table_sha256": facts["identity_table_sha256"],
               "environment": env_versions()}
        res["point"] = point_analysis(A)
        res["contract_replication"] = full_analysis(A, B_CONTRACT, BOOT_SEED, PERM_SEED)
        large = None
        if not a.skip_large:
            large = full_analysis(A, B_LARGE, BOOT_SEED, PERM_SEED)
            res["B_large_replication"] = large
        else:
            res["B_large_replication"] = {"skipped": True}
        extras = [full_analysis(A, B_CONTRACT, bs, ps) for bs, ps in zip(EXTRA_BOOT_SEEDS, EXTRA_PERM_SEEDS)]
        res["extra_seed_runs"] = [{"boot_seed": bs, "perm_seed": ps, "result": r}
                                  for bs, ps, r in zip(EXTRA_BOOT_SEEDS, EXTRA_PERM_SEEDS, extras)]
        res["stability"] = stability_study(A, res["contract_replication"], large, extras)
        res["finished_utc"] = utc_now()
        write_json(RUN_PATH, res)
        print(f"wrote {RUN_PATH.name}")
        return 0

    if a.compare:
        if not RUN_PATH.exists():
            raise SystemExit("REFUSED: run_results.json missing; execute --run first")
        run = json.loads(RUN_PATH.read_text(encoding="utf-8"))
        if run.get("script_sha256") != sha256_file(SCRIPT_PATH):
            raise SystemExit("REFUSED: run_results.json was produced by a different script version")
        mapping = None
        if a.mapping:
            mp = Path(a.mapping).resolve()
            if mp.parent != OUT_DIR:
                raise SystemExit("REFUSED: mapping file must be inside the review directory")
            mapping = json.loads(mp.read_text(encoding="utf-8"))
        res = compare(run, EVAL_DIR, mapping)
        res["created_utc"] = utc_now()
        res["script_sha256"] = sha256_file(SCRIPT_PATH)
        res["reference_file_sha256"] = {n: (sha256_file(EVAL_DIR / n) if (EVAL_DIR / n).exists() else None) for n in REFERENCE_OUTPUTS}
        res["mapping_sha256"] = sha256_file(Path(a.mapping).resolve()) if a.mapping else None
        write_json(OUT_DIR / "comparison_report.json", res)
        print(json.dumps({"overall": res["overall"], "components": {k: v["verdict"] for k, v in res["components"].items()}}, indent=2))
        return 0


if __name__ == "__main__":
    sys.exit(main())
