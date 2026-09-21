"""
Experiment 1.0 — Baseline environment/configuration audit, robust version.

Purpose:
    Validate the existing research infrastructure before implementing any
    LLM-judge API calls. This script makes NO API/model calls and does not
    modify research artifacts.

Key behavior:
    - Empty YAML configs are reported as configuration gaps, not guessed.
    - Missing optional provider SDKs are reported as NOT INSTALLED.
    - No secret values are read or printed.
    - No provider/model is invented.
    - Experiment 0 artifacts and ledger are rechecked.

Run:
    python scripts\08_audit_baseline_setup.py
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, NoReturn

import pandas as pd

try:
    import yaml
except ImportError as exc:
    raise RuntimeError(
        "PyYAML is required. Install it in the project venv with: pip install pyyaml"
    ) from exc


PROJECT_ROOT = Path(r"D:\rag-llm-judge-reliability")
CONFIG_DIR = PROJECT_ROOT / "configs"

EXPERIMENT_CONFIG = CONFIG_DIR / "experiment.yaml"
PATH_CONFIG = CONFIG_DIR / "paths.yaml"

CANONICAL_PATH = PROJECT_ROOT / "data" / "processed" / "memerag_ext_canonical.parquet"
ASSIGNMENT_PATH = PROJECT_ROOT / "splits" / "memerag_ext_nested_assignments.parquet"
SPLIT_MANIFEST_PATH = PROJECT_ROOT / "splits" / "memerag_ext_nested_manifest.json"

LEDGER_PATH = PROJECT_ROOT / "experiments" / "ledger.csv"
ENV_PATH = PROJECT_ROOT / ".env"
REQUIREMENTS_PATH = PROJECT_ROOT / "requirements.txt"

EXPECTED_SENTENCE_ROWS = 1352
EXPECTED_QUERIES = 750
EXPECTED_OUTER_FOLDS = 5
EXPECTED_INNER_FOLDS = 5

REQUIRED_CANONICAL_COLUMNS = {
    "language",
    "query_id",
    "sentence_id",
    "query",
    "context_json",
    "sentence",
    "gold_factuality",
    "gold_relevance",
    "gold_fine_grained_factuality",
}

# Use lightweight module probes only. Never import the SDK, so an absent
# package such as "google" cannot crash the audit.
PROVIDER_MODULES = {
    "OpenAI": "openai",
    "Anthropic": "anthropic",
    "Google GenAI": "google.genai",
    "Google Generative AI (legacy)": "google.generativeai",
}


def fail(message: str) -> NoReturn:
    raise RuntimeError(message)


def check_path(path: Path, description: str) -> None:
    if not path.exists():
        fail(f"Missing {description}: {path}")


def load_yaml(path: Path) -> dict[str, Any]:
    check_path(path, f"YAML config ({path.name})")

    try:
        with path.open("r", encoding="utf-8") as f:
            value = yaml.safe_load(f)
    except yaml.YAMLError as exc:
        fail(f"Invalid YAML in {path}: {exc}")

    if value is None:
        return {}

    if not isinstance(value, dict):
        fail(
            f"Expected YAML root mapping in {path}; "
            f"observed {type(value).__name__}"
        )

    return value


def nested_get(obj: dict[str, Any], path: str) -> Any:
    current: Any = obj

    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]

    return current


def find_first(
    obj: dict[str, Any],
    candidate_paths: list[str],
) -> tuple[str | None, Any]:
    for candidate in candidate_paths:
        value = nested_get(obj, candidate)
        if value is not None:
            return candidate, value
    return None, None


def inspect_canonical() -> dict[str, Any]:
    check_path(CANONICAL_PATH, "canonical MEMERAG dataset")

    df = pd.read_parquet(CANONICAL_PATH, engine="pyarrow")

    if len(df) != EXPECTED_SENTENCE_ROWS:
        fail(
            f"Canonical dataset row count mismatch: "
            f"expected {EXPECTED_SENTENCE_ROWS}, observed {len(df)}"
        )

    missing = sorted(REQUIRED_CANONICAL_COLUMNS - set(df.columns))
    if missing:
        fail(f"Canonical dataset missing columns: {missing}")

    unique_queries = df[["language", "query_id"]].drop_duplicates().shape[0]
    if unique_queries != EXPECTED_QUERIES:
        fail(
            f"Canonical query count mismatch: "
            f"expected {EXPECTED_QUERIES}, observed {unique_queries}"
        )

    languages = sorted(
        df["language"].astype(str).str.upper().unique().tolist()
    )

    return {
        "sentence_rows": len(df),
        "unique_queries": unique_queries,
        "languages": languages,
    }


def inspect_splits() -> dict[str, Any]:
    check_path(ASSIGNMENT_PATH, "nested split assignment")
    check_path(SPLIT_MANIFEST_PATH, "nested split manifest")

    assignments = pd.read_parquet(ASSIGNMENT_PATH, engine="pyarrow")

    try:
        with SPLIT_MANIFEST_PATH.open("r", encoding="utf-8") as f:
            manifest = json.load(f)
    except json.JSONDecodeError as exc:
        fail(f"Invalid nested split manifest JSON: {exc}")

    required = {
        "language",
        "query_id",
        "query_key",
        "context_group_id",
        "outer_fold",
        "inner_fold",
    }

    missing = sorted(required - set(assignments.columns))
    if missing:
        fail(f"Split assignment missing columns: {missing}")

    if len(assignments) != EXPECTED_QUERIES:
        fail(
            f"Split assignment row count mismatch: expected {EXPECTED_QUERIES}, "
            f"observed {len(assignments)}"
        )

    outer = sorted(
        int(x) for x in assignments["outer_fold"].unique().tolist()
    )
    inner = sorted(
        int(x) for x in assignments["inner_fold"].unique().tolist()
    )

    if outer != list(range(EXPECTED_OUTER_FOLDS)):
        fail(f"Unexpected outer folds: {outer}")

    if inner != list(range(EXPECTED_INNER_FOLDS)):
        fail(f"Unexpected inner folds: {inner}")

    return {
        "assignment_rows": len(assignments),
        "outer_folds": outer,
        "inner_folds": inner,
        "manifest_experiment_id": manifest.get("experiment_id"),
        "manifest_status": manifest.get("status"),
        "assignment_sha256": manifest.get("assignments", {}).get("sha256"),
    }


def inspect_ledger() -> dict[str, Any]:
    check_path(LEDGER_PATH, "experiment ledger")

    if LEDGER_PATH.stat().st_size == 0:
        fail("Experiment ledger is unexpectedly empty.")

    with LEDGER_PATH.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)

        if reader.fieldnames is None:
            fail("Experiment ledger has no header.")

        fieldnames = reader.fieldnames
        rows = list(reader)

    id_field = next(
        (
            name
            for name in ["experiment_id", "experiment", "id", "exp_id"]
            if name in fieldnames
        ),
        None,
    )

    if id_field is None:
        fail(
            f"Cannot identify experiment ID column in ledger. "
            f"Columns: {fieldnames}"
        )

    required_experiments = {
        "EXP0_MEMERAG_0_2",
        "EXP0_MEMERAG_0_4",
    }

    existing_ids = {
        row.get(id_field, "").strip()
        for row in rows
        if row.get(id_field)
    }

    missing = sorted(required_experiments - existing_ids)
    if missing:
        fail(f"Ledger missing frozen Experiment 0 entries: {missing}")

    return {
        "rows": len(rows),
        "columns": fieldnames,
        "id_column": id_field,
    }


def inspect_experiment_config(
    config: dict[str, Any],
) -> dict[str, Any]:
    provider_path, provider = find_first(
        config,
        [
            "baseline_judge.provider",
            "baseline.provider",
            "judge.provider",
            "provider",
        ],
    )

    model_path, model = find_first(
        config,
        [
            "baseline_judge.model",
            "baseline.model",
            "judge.model",
            "model",
        ],
    )

    temperature_path, temperature = find_first(
        config,
        [
            "baseline_judge.temperature",
            "baseline.temperature",
            "judge.temperature",
        ],
    )

    max_tokens_path, max_tokens = find_first(
        config,
        [
            "baseline_judge.max_tokens",
            "baseline.max_tokens",
            "judge.max_tokens",
        ],
    )

    return {
        "top_level_keys": sorted(config.keys()),
        "provider_path": provider_path,
        "provider_configured": provider is not None,
        "model_path": model_path,
        "model_configured": model is not None,
        "temperature_path": temperature_path,
        "temperature_configured": temperature is not None,
        "max_tokens_path": max_tokens_path,
        "max_tokens_configured": max_tokens is not None,
    }


def inspect_provider_sdks() -> dict[str, bool]:
    result: dict[str, bool] = {}

    for display_name, module_name in PROVIDER_MODULES.items():
        try:
            result[display_name] = importlib.util.find_spec(module_name) is not None
        except (ModuleNotFoundError, ValueError):
            # Example: google.genai when the parent google package is absent.
            result[display_name] = False

    return result


def main() -> int:
    try:
        if not PROJECT_ROOT.exists():
            fail(f"Project root does not exist: {PROJECT_ROOT}")

        if Path.cwd().resolve() != PROJECT_ROOT.resolve():
            fail(
                "Run this script from the project root:\n"
                f"Expected: {PROJECT_ROOT}\n"
                f"Observed: {Path.cwd().resolve()}"
            )

        print("=" * 70)
        print("BASELINE JUDGE ENVIRONMENT / CONFIGURATION AUDIT")
        print("=" * 70)
        print()

        print("Project:")
        print(f"  Root: {PROJECT_ROOT}")
        print(f"  Python: {sys.version.split()[0]}")
        print(f"  .env present: {'YES' if ENV_PATH.exists() else 'NO'}")
        print(
            f"  requirements.txt present: "
            f"{'YES' if REQUIREMENTS_PATH.exists() else 'NO'}"
        )
        print()

        canonical = inspect_canonical()
        print("Canonical MEMERAG:")
        print(f"  Sentence rows: {canonical['sentence_rows']}")
        print(f"  Unique queries: {canonical['unique_queries']}")
        print(f"  Languages: {canonical['languages']}")
        print()

        splits = inspect_splits()
        print("Nested splits:")
        print(f"  Assignment rows: {splits['assignment_rows']}")
        print(f"  Outer folds: {splits['outer_folds']}")
        print(f"  Inner folds: {splits['inner_folds']}")
        print(f"  Manifest experiment: {splits['manifest_experiment_id']}")
        print(f"  Manifest status: {splits['manifest_status']}")
        print()

        ledger = inspect_ledger()
        print("Ledger:")
        print(f"  Rows: {ledger['rows']}")
        print(f"  Columns: {ledger['columns']}")
        print("  Frozen Experiment 0 entries: PASS")
        print()

        experiment_config = load_yaml(EXPERIMENT_CONFIG)
        path_config = load_yaml(PATH_CONFIG)

        config_summary = inspect_experiment_config(experiment_config)

        print("Experiment config:")
        print(f"  Top-level keys: {config_summary['top_level_keys']}")
        print(
            "  Provider configured: "
            f"{'YES' if config_summary['provider_configured'] else 'NO'}"
            + (
                f" (key={config_summary['provider_path']})"
                if config_summary["provider_configured"]
                else ""
            )
        )
        print(
            "  Model configured: "
            f"{'YES' if config_summary['model_configured'] else 'NO'}"
            + (
                f" (key={config_summary['model_path']})"
                if config_summary["model_configured"]
                else ""
            )
        )
        print(
            "  Temperature configured: "
            f"{'YES' if config_summary['temperature_configured'] else 'NO'}"
        )
        print(
            "  Max tokens configured: "
            f"{'YES' if config_summary['max_tokens_configured'] else 'NO'}"
        )
        print()

        print("Paths config:")
        print(f"  Top-level keys: {sorted(path_config.keys())}")
        print()

        print("Provider SDK availability:")
        sdk_status = inspect_provider_sdks()
        for provider, available in sdk_status.items():
            print(
                f"  {provider}: "
                f"{'INSTALLED' if available else 'NOT INSTALLED'}"
            )
        print()

        print("=" * 70)
        print("BASELINE SETUP AUDIT COMPLETE")
        print("=" * 70)

        configuration_gaps: list[str] = []

        if not config_summary["provider_configured"]:
            configuration_gaps.append("baseline judge provider")
        if not config_summary["model_configured"]:
            configuration_gaps.append("baseline judge model")

        if not config_summary["top_level_keys"]:
            configuration_gaps.append("experiment.yaml is empty")

        if not path_config:
            configuration_gaps.append("paths.yaml is empty")

        if not ENV_PATH.exists():
            print(
                "Environment note: .env is absent. This is acceptable only if "
                "credentials will be supplied through another explicitly "
                "documented mechanism."
            )

        if configuration_gaps:
            print(
                "Configuration gaps:"
                f" {', '.join(configuration_gaps)}"
            )
            print(
                "NO API runner will be implemented yet. "
                "The baseline provider, model, and configuration schema must "
                "be explicit before making any judge calls."
            )
            return 0

        print("Baseline provider/model configuration: PRESENT")
        print(
            "Next step: implement the provider-agnostic baseline judge runner "
            "against this locked configuration."
        )
        return 0

    except Exception as exc:
        print()
        print("=" * 70)
        print("BASELINE SETUP AUDIT FAILED")
        print("=" * 70)
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
