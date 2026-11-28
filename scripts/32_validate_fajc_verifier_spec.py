"""
32_validate_fajc_verifier_spec.py

Offline validation of the FAJC-RAG ANI/CON verifier development specification.

This script:
- validates the FAJC development/calibration artifact identity,
- validates the actual artifact schema,
- validates development/calibration partition structure,
- checks query-level separation,
- validates the ANI/CON verifier prompt module,
- confirms verifier prompts are still development candidates,
- performs NO model/API calls,
- does NOT inspect or use outer-test labels.

This is a structural validation step only.
It does not freeze the verifier specification.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pandas as pd


# ---------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEVELOPMENT_PATH = (
    PROJECT_ROOT
    / "experiments"
    / "runs"
    / "fajc_rag"
    / "development"
    / "fajc_development_calibration.parquet"
)

PROMPT_PATH = PROJECT_ROOT / "src" / "prompts" / "fajc_verifiers.py"

AUDIT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "experiments"
    / "runs"
    / "fajc_rag"
    / "development"
)


# ---------------------------------------------------------------------
# Locked artifact identity
# ---------------------------------------------------------------------

EXPECTED_DEVELOPMENT_SHA256 = (
    "a9269f7d7071dd3ee3b3d7e919d29d7ff8df6e18f8db435629ce8c64f9714511"
)

EXPECTED_ROWS = 5408

EXPECTED_OUTER_FOLDS = {0, 1, 2, 3, 4}

EXPECTED_PARTITIONS = {
    "development",
    "calibration",
}


# ---------------------------------------------------------------------
# Actual artifact schema
# ---------------------------------------------------------------------

REQUIRED_COLUMNS = [
    "outer_evaluation_fold",
    "fajc_partition",
    "language",
    "query_id",
    "sentence_id",
    "query",
    "context_json",
    "sentence",
]

REQUIRED_ROUTER_COLUMNS = [
    "gold_factuality",
    "gold_fine_grained_factuality",
    "router_target",
    "router_input_text",
]


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


def load_prompt_module(path: Path):
    spec = importlib.util.spec_from_file_location(
        "fajc_verifiers",
        path,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Could not load verifier prompt module: {path}"
        )

    module = importlib.util.module_from_spec(spec)

    # Register the dynamically imported module before execution.
    # This makes its module namespace resolvable by Pydantic when
    # rebuilding forward/deferred annotations.
    import sys

    sys.modules[spec.name] = module

    spec.loader.exec_module(module)

    return module


def fail(message: str):
    raise RuntimeError(message)


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main() -> int:
    print("=" * 70)
    print("FAJC-RAG VERIFIER SPECIFICATION OFFLINE VALIDATION")
    print("=" * 70)

    # -------------------------------------------------------------
    # 1. Development artifact
    # -------------------------------------------------------------

    if not DEVELOPMENT_PATH.exists():
        fail(
            f"Missing FAJC development artifact:\n"
            f"{DEVELOPMENT_PATH}"
        )

    # -------------------------------------------------------------
    # 2. SHA-256
    # -------------------------------------------------------------

    development_sha = sha256_file(DEVELOPMENT_PATH)

    print(f"Development SHA-256 : {development_sha}")

    if development_sha != EXPECTED_DEVELOPMENT_SHA256:
        fail(
            "Development artifact SHA-256 mismatch.\n"
            f"Expected: {EXPECTED_DEVELOPMENT_SHA256}\n"
            f"Actual:   {development_sha}"
        )

    print("PASS — development artifact SHA-256 matches")

    # -------------------------------------------------------------
    # 3. Load artifact
    # -------------------------------------------------------------

    df = pd.read_parquet(DEVELOPMENT_PATH)

    print(f"Rows                 : {len(df)}")

    if len(df) != EXPECTED_ROWS:
        fail(
            f"Unexpected row count: {len(df)} "
            f"(expected {EXPECTED_ROWS})"
        )

    print("PASS — expected row count")

    # -------------------------------------------------------------
    # 4. Required columns
    # -------------------------------------------------------------

    missing = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing:
        fail(
            f"Development artifact missing columns: {missing}"
        )

    missing_router = [
        column
        for column in REQUIRED_ROUTER_COLUMNS
        if column not in df.columns
    ]

    if missing_router:
        fail(
            f"Development artifact missing router columns: "
            f"{missing_router}"
        )

    print("PASS — required artifact columns present")

    # -------------------------------------------------------------
    # 5. Outer folds
    # -------------------------------------------------------------

    folds = set(
        df["outer_evaluation_fold"]
        .dropna()
        .astype(int)
        .unique()
        .tolist()
    )

    print(f"Outer folds          : {sorted(folds)}")

    if folds != EXPECTED_OUTER_FOLDS:
        fail(
            "Unexpected outer-fold set.\n"
            f"Expected: {sorted(EXPECTED_OUTER_FOLDS)}\n"
            f"Actual:   {sorted(folds)}"
        )

    print("PASS — five expected outer-evaluation folds")

    # -------------------------------------------------------------
    # 6. Partitions
    # -------------------------------------------------------------

    partitions = set(
        df["fajc_partition"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    print(f"Partitions           : {sorted(partitions)}")

    if partitions != EXPECTED_PARTITIONS:
        fail(
            "Unexpected FAJC partition set.\n"
            f"Expected: {sorted(EXPECTED_PARTITIONS)}\n"
            f"Actual:   {sorted(partitions)}"
        )

    print("PASS — development/calibration partitions present")

    # -------------------------------------------------------------
    # 7. Partition counts
    # -------------------------------------------------------------

    partition_counts = (
        df["fajc_partition"]
        .value_counts()
        .sort_index()
        .to_dict()
    )

    print(f"Partition counts     : {partition_counts}")

    if any(count <= 0 for count in partition_counts.values()):
        fail("One or more FAJC partitions are empty.")

    print("PASS — both partitions are non-empty")

    # -------------------------------------------------------------
    # 8. Query-level separation
    # -------------------------------------------------------------

    if "query_key" not in df.columns:
        fail(
            "Development artifact does not contain query_key; "
            "cannot validate query-level separation."
        )

    overlap_errors = []

    for fold in sorted(EXPECTED_OUTER_FOLDS):
        fold_df = df[
            df["outer_evaluation_fold"].astype(int) == fold
        ]

        dev_keys = set(
            fold_df.loc[
                fold_df["fajc_partition"] == "development",
                "query_key",
            ]
            .astype(str)
            .tolist()
        )

        cal_keys = set(
            fold_df.loc[
                fold_df["fajc_partition"] == "calibration",
                "query_key",
            ]
            .astype(str)
            .tolist()
        )

        overlap = dev_keys & cal_keys

        if overlap:
            overlap_errors.append(
                {
                    "outer_fold": fold,
                    "overlap_count": len(overlap),
                    "examples": sorted(overlap)[:10],
                }
            )

    if overlap_errors:
        fail(
            "Development/calibration query overlap detected:\n"
            + json.dumps(overlap_errors, indent=2)
        )

    print(
        "PASS — no development/calibration query overlap "
        "within any outer fold"
    )

    # -------------------------------------------------------------
    # 9. Required identity fields
    # -------------------------------------------------------------

    identity_columns = [
        "language",
        "query_id",
        "sentence_id",
        "query",
        "context_json",
        "sentence",
    ]

    for column in identity_columns:
        if df[column].isna().any():
            fail(
                f"Null values found in required identity column: "
                f"{column}"
            )

    print("PASS — required identity fields are non-null")

    # -------------------------------------------------------------
    # 10. Router targets
    # -------------------------------------------------------------

    valid_router_targets = {
        "ANI",
        "CON",
        "NONE",
    }

    router_targets = set(
        df["router_target"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    print(f"Router targets       : {sorted(router_targets)}")

    invalid_targets = router_targets - valid_router_targets

    if invalid_targets:
        fail(
            f"Unexpected router targets: "
            f"{sorted(invalid_targets)}"
        )

    if len(router_targets) != 3:
        fail(
            "Expected all three router targets "
            "(ANI, CON, NONE) to be represented."
        )

    print("PASS — ANI/CON/NONE router targets valid")

    # -------------------------------------------------------------
    # 11. Load verifier module
    # -------------------------------------------------------------

    if not PROMPT_PATH.exists():
        fail(
            f"Missing verifier prompt module:\n"
            f"{PROMPT_PATH}"
        )

    verifier_module = load_prompt_module(PROMPT_PATH)

    print(f"Verifier module      : {PROMPT_PATH}")

    # -------------------------------------------------------------
    # 12. Expected module interface
    # -------------------------------------------------------------

    if not hasattr(verifier_module, "VERIFIER_SPECS"):
        fail(
            "Verifier module does not expose VERIFIER_SPECS."
        )

    if not hasattr(verifier_module, "get_verifier_spec"):
        fail(
            "Verifier module does not expose get_verifier_spec()."
        )

    if not hasattr(verifier_module, "format_verifier_input"):
        fail(
            "Verifier module does not expose "
            "format_verifier_input()."
        )

    verifier_specs = verifier_module.VERIFIER_SPECS

    if set(verifier_specs.keys()) != {"ANI", "CON"}:
        fail(
            "Expected verifier specifications for exactly "
            "ANI and CON."
        )

    print("PASS — ANI and CON verifier specifications present")

    # -------------------------------------------------------------
    # 13. Prompt development status
    # -------------------------------------------------------------

    for verifier_name in ("ANI", "CON"):
        spec = verifier_specs[verifier_name]

        prompt_version = spec.get("prompt_version")

        if not isinstance(prompt_version, str):
            fail(
                f"{verifier_name} prompt_version is missing "
                "or is not a string."
            )

        if not prompt_version.endswith("-development"):
            fail(
                f"{verifier_name} prompt does not appear to be "
                f"a development candidate: {prompt_version}"
            )

        system_instruction = spec.get("system_instruction")

        if not isinstance(system_instruction, str):
            fail(
                f"{verifier_name} system_instruction is missing "
                "or is not a string."
            )

        if not system_instruction.strip():
            fail(
                f"{verifier_name} system_instruction is empty."
            )

        print(
            f"PASS — {verifier_name} verifier remains "
            f"development candidate ({prompt_version})"
        )

    # -------------------------------------------------------------
    # 14. Validate Pydantic schema
    # -------------------------------------------------------------

    if not hasattr(verifier_module, "FactualityJudgment"):
        fail(
            "Verifier module does not expose FactualityJudgment."
        )

    judgment_model = verifier_module.FactualityJudgment

    # IMPORTANT:
    # The verifier module is loaded dynamically. Pydantic may defer
    # annotation resolution in this situation. Explicitly rebuild
    # the model before requesting its JSON schema.
    try:
        judgment_model.model_rebuild()
    except Exception as exc:
        fail(
            "Could not rebuild FactualityJudgment with Pydantic.\n"
            f"{type(exc).__name__}: {exc}"
        )

    try:
        schema = judgment_model.model_json_schema()
    except Exception as exc:
        fail(
            "Could not generate FactualityJudgment JSON schema.\n"
            f"{type(exc).__name__}: {exc}"
        )

    required_fields = set(
        schema.get("required", [])
    )

    expected_fields = {
        "verdict",
        "rationale",
    }

    if required_fields != expected_fields:
        fail(
            "Unexpected verifier output schema.\n"
            f"Expected required fields: "
            f"{sorted(expected_fields)}\n"
            f"Actual required fields:   "
            f"{sorted(required_fields)}"
        )

    print(
        "PASS — verifier output schema contains "
        "verdict + rationale"
    )

    # -------------------------------------------------------------
    # 15. Verdict domain
    # -------------------------------------------------------------

    verdict_schema = schema.get(
        "properties",
        {},
    ).get(
        "verdict",
        {},
    )

    verdict_values = set(
        verdict_schema.get("enum", [])
    )

    expected_verdicts = {
        "Supported",
        "Not Supported",
    }

    if verdict_values != expected_verdicts:
        fail(
            "Unexpected verdict values.\n"
            f"Expected: {sorted(expected_verdicts)}\n"
            f"Actual:   {sorted(verdict_values)}"
        )

    print(
        "PASS — Supported/Not Supported verdict domain"
    )

    # -------------------------------------------------------------
    # 16. Offline-only confirmation
    # -------------------------------------------------------------

    print("PASS — validation is offline-only")

    # -------------------------------------------------------------
    # 17. Write audit report
    # -------------------------------------------------------------

    AUDIT_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    audit = {
        "validation": "PASS",
        "development_artifact": str(DEVELOPMENT_PATH),
        "development_sha256": development_sha,
        "rows": int(len(df)),
        "outer_evaluation_folds": sorted(folds),
        "partitions": sorted(partitions),
        "partition_counts": partition_counts,
        "verifier_module": str(PROMPT_PATH),
        "verifiers": {
            "ANI": verifier_specs["ANI"]["prompt_version"],
            "CON": verifier_specs["CON"]["prompt_version"],
        },
        "outer_test_rows_used": False,
        "model_calls": False,
        "api_calls": False,
        "note": (
            "Offline structural validation only. "
            "ANI/CON verifier wording remains a development "
            "candidate and has not been frozen."
        ),
    }

    audit_json_path = (
        AUDIT_OUTPUT_DIR
        / "fajc_verifier_spec_validation.json"
    )

    audit_json_path.write_text(
        json.dumps(
            audit,
            indent=2,
        ),
        encoding="utf-8",
    )

    # -------------------------------------------------------------
    # Final
    # -------------------------------------------------------------

    print()
    print("=" * 70)
    print("PASS — FAJC-RAG VERIFIER SPECIFICATION OFFLINE VALIDATION")
    print("=" * 70)
    print(f"Audit JSON: {audit_json_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())