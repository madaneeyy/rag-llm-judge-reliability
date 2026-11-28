#!/usr/bin/env python3
"""Read-only inspection of the frozen FAJC NLI router decision contract.
No labels are loaded, no inference is run, and no files are written.
Run from the repository root.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path.cwd()
POLICY_ROOT = ROOT / "experiments/runs/fajc_rag/router_v1_2_nli_calibration_policy"
CALIBRATION_SCRIPT = ROOT / "scripts/35_calibrate_fajc_nli_router_v1_2.py"
DEV_FEATURE_SHA = "55daa2b39a29a9884510258a51f90a58131e0a6927d339e822049b6c5b2d5b92"

print("=" * 88)
print("FAJC FROZEN ROUTER CONTRACT INSPECTION")
print("Read-only: no labels loaded, no predictions generated, no files written")
print("=" * 88)
print(f"Repository: {ROOT}")

if not POLICY_ROOT.exists():
    raise SystemExit(f"Missing policy root: {POLICY_ROOT}")

# Inspect fold-specific frozen policy metadata and the serialized estimator interface only.
try:
    import joblib
except Exception as exc:
    raise SystemExit(f"Could not import joblib in current environment: {exc}")

for fold in range(5):
    folder = POLICY_ROOT / f"outer_fold_{fold}"
    policy_path = folder / "frozen_routing_policy.json"
    model_path = folder / "nli_router.joblib"
    print(f"\n--- OUTER FOLD {fold} ---")
    for path in (policy_path, model_path):
        print(f"{'FOUND' if path.is_file() else 'MISSING'}: {path.relative_to(ROOT)}")
    if not policy_path.is_file() or not model_path.is_file():
        continue
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    print("policy outer_fold:", policy.get("outer_fold"))
    print("threshold:", policy.get("threshold"))
    print("routing_rule:", json.dumps(policy.get("routing_rule"), ensure_ascii=False))
    print("classifier_fit_on:", policy.get("classifier_fit_on"))
    print("threshold_selected_on:", policy.get("threshold_selected_on"))
    print("features_sha256_matches_frozen_DEV/CAL:", policy.get("features_sha256") == DEV_FEATURE_SHA)
    print("feature_columns:", policy.get("feature_columns"))
    estimator = joblib.load(model_path)
    print("estimator_type:", f"{type(estimator).__module__}.{type(estimator).__name__}")
    print("classes_:", getattr(estimator, "classes_", None))
    print("n_features_in_:", getattr(estimator, "n_features_in_", None))
    print("feature_names_in_:", list(getattr(estimator, "feature_names_in_", [])))
    if hasattr(estimator, "get_params"):
        params = estimator.get_params(deep=False)
        safe_params = {
            k: params.get(k) for k in ("C", "class_weight", "max_iter", "solver", "random_state")
            if k in params
        }
        print("key_estimator_params:", safe_params)

# Print calibration-script function names to locate the authoritative decision rule,
# without dumping the entire script.
print("\n--- CALIBRATION SCRIPT DECISION-LOGIC SYMBOLS ---")
if not CALIBRATION_SCRIPT.is_file():
    print("Calibration script missing:", CALIBRATION_SCRIPT)
else:
    source = CALIBRATION_SCRIPT.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(CALIBRATION_SCRIPT))
    relevant = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            name = node.name.lower()
            if any(t in name for t in ("route", "predict", "decision", "threshold", "classif", "probab", "score")):
                relevant.append((node.name, node.lineno, node.end_lineno))
    for name, start, end in relevant:
        print(f"{name}: lines {start}-{end}")
    if not relevant:
        print("No top-level routing/prediction helper functions found; inspect named functions in the calibration script manually.")

print("\nInspection complete. No inference was run and no files were written.")
