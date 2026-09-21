"""
Experiment 1.1 — Freeze the completed baseline smoke-test audit.

This script reads the independent smoke audit and records it in the experiment
ledger. It does not rerun any model and does not modify the historical smoke
JSONL/manifest.

Run:
    python scripts\15_freeze_baseline_smoke.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, NoReturn


PROJECT_ROOT = Path(r"D:\rag-llm-judge-reliability")
AUDIT_JSON = PROJECT_ROOT / "reports" / "baseline" / "baseline_smoke_independent_audit.json"
LEDGER = PROJECT_ROOT / "experiments" / "ledger.csv"

EXPERIMENT_ID = "EXP1_1_BASELINE_SMOKE"


def fail(message: str) -> NoReturn:
    raise RuntimeError(message)


def main() -> int:
    try:
        if Path.cwd().resolve() != PROJECT_ROOT.resolve():
            fail(
                "Run from project root:\n"
                f"Expected: {PROJECT_ROOT}\n"
                f"Observed: {Path.cwd().resolve()}"
            )

        if not AUDIT_JSON.exists():
            fail(f"Missing independent smoke audit: {AUDIT_JSON}")

        if not LEDGER.exists():
            fail(f"Missing experiment ledger: {LEDGER}")

        audit: dict[str, Any] = json.loads(
            AUDIT_JSON.read_text(encoding="utf-8")
        )

        if audit.get("status") != "PASS":
            fail(
                f"Smoke audit is not PASS: {audit.get('status')!r}"
            )

        if audit.get("successful_records") != 10:
            fail(
                "Expected 10 successful smoke records; observed "
                f"{audit.get('successful_records')}"
            )

        if audit.get("failed_records") != 0:
            fail(
                "Expected 0 failed smoke records; observed "
                f"{audit.get('failed_records')}"
            )

        with LEDGER.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                fail("Ledger has no header.")
            fieldnames = reader.fieldnames
            rows = list(reader)

        required_columns = {
            "experiment_id",
            "status",
            "date",
            "description",
            "result",
            "artifact",
        }
        missing = sorted(required_columns - set(fieldnames))
        if missing:
            fail(f"Ledger missing required columns: {missing}")

        existing = [
            row for row in rows
            if row.get("experiment_id", "").strip() == EXPERIMENT_ID
        ]

        entry = {
            "experiment_id": EXPERIMENT_ID,
            "status": "PASS_WITH_METADATA_WARNING",
            "date": audit.get("manifest", "independent-audit-derived"),
            "description": (
                "Baseline judge infrastructure smoke test: 5 examples per "
                "hosted primary judge; structured-output and artifact-integrity "
                "validation completed."
            ),
            "result": (
                "10/10 generation calls succeeded. Groq GPT-OSS 120B: 5/5; "
                "Gemini 3.5 Flash-Lite: 5/5. No scientific accuracy metric "
                "was computed. Historical smoke artifact contains a stale "
                "Gemini judge_id label, while the recorded model is correctly "
                "gemini-3.5-flash-lite."
            ),
            "artifact": (
                f"{audit['manifest']}; {audit['jsonl']}; "
                f"{AUDIT_JSON}"
            ),
        }

        if existing:
            if len(existing) != 1:
                fail(
                    f"Expected at most one ledger entry for {EXPERIMENT_ID}; "
                    f"found {len(existing)}."
                )

            for column, expected_value in entry.items():
                if existing[0].get(column, "") != expected_value:
                    fail(
                        f"Existing ledger entry conflicts in {column!r}.\n"
                        f"Expected: {expected_value}\n"
                        f"Observed: {existing[0].get(column, '')}"
                    )

            print(f"Ledger entry already frozen and matches: {EXPERIMENT_ID}")
            return 0

        new_row = {column: "" for column in fieldnames}
        for column, value in entry.items():
            new_row[column] = value

        with LEDGER.open("a", encoding="utf-8", newline="") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writerow(new_row)

        print("=" * 70)
        print("BASELINE SMOKE FREEZE COMPLETE")
        print("=" * 70)
        print(f"Experiment ID: {EXPERIMENT_ID}")
        print("Status       : PASS_WITH_METADATA_WARNING")
        print(f"Ledger       : {LEDGER}")
        print("=" * 70)
        return 0

    except Exception as exc:
        print("=" * 70)
        print("BASELINE SMOKE FREEZE FAILED")
        print("=" * 70)
        print(str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
