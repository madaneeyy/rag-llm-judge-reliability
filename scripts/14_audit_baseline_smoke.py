"""
Experiment 1.1b — Independent audit of the completed baseline smoke test.

This script reads the most recent:
    experiments/runs/baseline/smoke/*_manifest.json
    experiments/runs/baseline/smoke/*.jsonl

It does NOT make API calls and does NOT alter existing smoke artifacts.

It verifies:
- exactly 10 attempted records;
- 5 successful Groq records;
- 5 successful Gemini records;
- zero failed records;
- exact model IDs in the manifest;
- prompt version;
- no gold-label fields in the model input/output artifact;
- raw provider responses present for successful calls;
- usage metadata present when the provider returned it;
- expected API cost field remains 0.0;
- tools/web/external retrieval disabled;
- one example per language per judge;
- no duplicate judge/example keys.

Important:
    The previous smoke-run output displayed the legacy Gemini judge_id
    `gemini_3_8_flash`. This auditor treats that as a metadata warning only if
    the recorded model is actually `gemini-3.5-flash-lite`. A future smoke
    runner has been corrected to use `gemini_3_5_flash_lite`.

Run:
    python scripts\14_audit_baseline_smoke.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, NoReturn

PROJECT_ROOT = Path(r"D:\rag-llm-judge-reliability")

SMOKE_DIR = PROJECT_ROOT / "experiments" / "runs" / "baseline" / "smoke"
AUDIT_DIR = PROJECT_ROOT / "reports" / "baseline"

EXPECTED_COUNTS = {
    "groq_gpt_oss_120b": 5,
    "gemini_3_5_flash_lite": 5,
}

EXPECTED_MODELS = {
    "groq_gpt_oss_120b": ("groq", "openai/gpt-oss-120b"),
    "gemini_3_5_flash_lite": (
        "google_gemini",
        "gemini-3.5-flash-lite",
    ),
}

EXPECTED_LANGUAGES = {"DE", "EN", "ES", "FR", "HI"}
EXPECTED_COST = 0.0


def fail(message: str) -> NoReturn:
    raise RuntimeError(message)


def load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        fail(f"Invalid JSON: {path}: {exc}")


def find_latest_manifest() -> Path:
    manifests = sorted(
        SMOKE_DIR.glob("*_manifest.json"),
        key=lambda p: p.stat().st_mtime_ns,
    )

    if not manifests:
        fail(f"No smoke manifest found in {SMOKE_DIR}")

    return manifests[-1]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue

            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                fail(
                    f"Invalid JSONL record at {path}:{line_number}: {exc}"
                )

            if not isinstance(obj, dict):
                fail(
                    f"JSONL record at {path}:{line_number} is not an object"
                )

            rows.append(obj)

    return rows


def audit() -> dict[str, Any]:
    manifest_path = find_latest_manifest()
    manifest = load_json(manifest_path)

    if not isinstance(manifest, dict):
        fail("Smoke manifest root must be an object.")

    timestamp = manifest.get("timestamp_utc")
    if not isinstance(timestamp, str) or not timestamp:
        fail("Smoke manifest has no valid timestamp_utc.")

    jsonl_path = SMOKE_DIR / f"smoke_{timestamp}.jsonl"

    if not jsonl_path.exists():
        fail(
            "Could not find JSONL corresponding to manifest timestamp:\n"
            f"{jsonl_path}"
        )

    rows = read_jsonl(jsonl_path)

    if len(rows) != 10:
        fail(
            f"Expected exactly 10 smoke records; observed {len(rows)}"
        )

    if manifest.get("total_attempted") != 10:
        fail(
            "Manifest total_attempted mismatch: "
            f"{manifest.get('total_attempted')}"
        )

    successful = [
        row for row in rows
        if row.get("record_type") == "smoke_judgment"
    ]
    failures = [
        row for row in rows
        if row.get("record_type") == "smoke_failure"
    ]

    if len(successful) != 10:
        fail(
            f"Expected 10 successful judgment records; observed {len(successful)}"
        )

    if failures:
        fail(f"Smoke artifact contains {len(failures)} failure records.")

    counts: dict[str, int] = {}
    metadata_warnings: list[str] = []
    keys: set[tuple[str, str, int]] = set()

    for row in successful:
        judge_id = row.get("judge_id")
        provider = row.get("provider")
        model = row.get("model")
        language = row.get("language")
        query_id = row.get("query_id")
        sentence_id = row.get("sentence_id")

        if not all(
            isinstance(x, str)
            for x in [judge_id, provider, model, language, query_id]
        ):
            fail(f"Missing/invalid judge metadata in record: {row}")

        if not isinstance(sentence_id, int):
            fail(
                f"sentence_id must be int; observed "
                f"{type(sentence_id).__name__}: {sentence_id!r}"
            )

        language = language.upper()
        counts[judge_id] = counts.get(judge_id, 0) + 1

        key = (judge_id, query_id, sentence_id)
        if key in keys:
            fail(f"Duplicate judge/example key: {key}")
        keys.add(key)

        expected = EXPECTED_MODELS.get(judge_id)

        if expected is None:
            # The older smoke run may contain the stale metadata label.
            if (
                judge_id == "gemini_3_8_flash"
                and provider == "google_gemini"
                and model == "gemini-3.5-flash-lite"
            ):
                metadata_warnings.append(
                    "Legacy Gemini judge_id `gemini_3_8_flash` was present, "
                    "but the recorded model is correctly "
                    "`gemini-3.5-flash-lite`. This is a metadata-label issue, "
                    "not a model-identity mismatch."
                )
            else:
                fail(
                    f"Unexpected judge_id/model pair: "
                    f"{judge_id!r} / {model!r}"
                )
        else:
            expected_provider, expected_model = expected
            if provider != expected_provider:
                fail(
                    f"{judge_id}: expected provider {expected_provider!r}, "
                    f"observed {provider!r}"
                )
            if model != expected_model:
                fail(
                    f"{judge_id}: expected model {expected_model!r}, "
                    f"observed {model!r}"
                )

        if language not in EXPECTED_LANGUAGES:
            fail(f"Unexpected language: {language}")

        if row.get("prompt_version") != "baseline-factuality-v1":
            fail(
                f"Unexpected prompt version for {judge_id}: "
                f"{row.get('prompt_version')!r}"
            )

        if row.get("expected_api_cost_usd") != EXPECTED_COST:
            fail(
                f"Unexpected expected_api_cost_usd for {judge_id}: "
                f"{row.get('expected_api_cost_usd')!r}"
            )

        for flag in [
            "tools_enabled",
            "web_search_enabled",
            "external_retrieval_enabled",
        ]:
            if row.get(flag) is not False:
                fail(
                    f"{judge_id}: {flag} must be False; "
                    f"observed {row.get(flag)!r}"
                )

        verdict = row.get("verdict")
        if verdict not in {"Supported", "Not Supported"}:
            fail(f"Invalid verdict in smoke record: {verdict!r}")

        rationale = row.get("rationale")
        if not isinstance(rationale, str) or not rationale.strip():
            fail("Successful smoke record has empty rationale.")

        raw_response = row.get("raw_response")
        if raw_response is None:
            fail(f"Missing raw_response for {judge_id} {language}")

        usage = row.get("usage")
        if not isinstance(usage, dict):
            fail(
                f"Usage metadata must be a dict for {judge_id} {language}; "
                f"observed {type(usage).__name__}"
            )

        # The completed smoke artifact schema does not retain the full model
        # input. Therefore we cannot independently prove from this JSONL alone
        # that gold labels were absent from the transmitted request.
        # We require, however, that the stored result record itself contains no
        # gold/human-label fields.
        forbidden_record_keys = {
            "gold_factuality",
            "gold_relevance",
            "gold_fine_grained_factuality",
            "raw_factuality_json",
            "raw_relevance_json",
            "raw_fine_grained_factuality_json",
            "gold_labels",
            "human_annotations",
        }

        leaked = forbidden_record_keys.intersection(row.keys())
        if leaked:
            fail(
                f"Gold/human-label fields present in smoke record: {sorted(leaked)}"
            )

        # Record this as a limitation rather than treating absence of an input
        # field as proof of non-leakage.
        metadata_warnings.append(
            "The smoke JSONL does not retain the exact transmitted prompt/input, "
            "so non-leakage of gold labels cannot be independently proven from "
            "the smoke artifact alone. The smoke runner source must enforce that "
            "property for the future full-run audit."
        )

    # Convert the legacy ID to the current semantic identity for count checks.
    normalized_counts = {
        ("gemini_3_5_flash_lite" if key == "gemini_3_8_flash" else key): value
        for key, value in counts.items()
    }

    if normalized_counts != EXPECTED_COUNTS:
        fail(
            f"Judge call counts mismatch.\n"
            f"Expected: {EXPECTED_COUNTS}\n"
            f"Observed: {normalized_counts}"
        )

    languages_by_judge: dict[str, set[str]] = {}

    for row in successful:
        judge_id = row["judge_id"]
        semantic_id = (
            "gemini_3_5_flash_lite"
            if judge_id == "gemini_3_8_flash"
            else judge_id
        )
        languages_by_judge.setdefault(semantic_id, set()).add(
            str(row["language"]).upper()
        )

    for judge_id, languages in languages_by_judge.items():
        if languages != EXPECTED_LANGUAGES:
            fail(
                f"{judge_id}: expected one example from each language; "
                f"observed {sorted(languages)}"
            )

    # Manifest checks.
    if manifest.get("status") != "PASS":
        fail(
            f"Smoke manifest status is not PASS: "
            f"{manifest.get('status')!r}"
        )

    if manifest.get("successful") != 10:
        fail(
            f"Manifest successful count mismatch: {manifest.get('successful')}"
        )

    if manifest.get("failures") != 0:
        fail(
            f"Manifest failure count mismatch: {manifest.get('failures')}"
        )

    if manifest.get("expected_api_cost_usd") != EXPECTED_COST:
        fail(
            "Manifest expected_api_cost_usd is not 0.0."
        )

    return {
        "status": "PASS",
        "experiment_id": "EXP1_1B_BASELINE_SMOKE_AUDIT",
        "manifest": str(manifest_path),
        "jsonl": str(jsonl_path),
        "successful_records": len(successful),
        "failed_records": len(failures),
        "judge_counts": normalized_counts,
        "languages_by_judge": {
            key: sorted(value)
            for key, value in sorted(languages_by_judge.items())
        },
        "metadata_warnings": sorted(set(metadata_warnings)),
        "expected_api_cost_usd": EXPECTED_COST,
        "scientific_accuracy_computed": False,
    }


def write_report(result: dict[str, Any]) -> None:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    json_path = AUDIT_DIR / "baseline_smoke_independent_audit.json"
    md_path = AUDIT_DIR / "baseline_smoke_independent_audit.md"

    json_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Baseline Smoke Test — Independent Audit",
        "",
        f"- Status: **{result['status']}**",
        f"- Experiment ID: `{result['experiment_id']}`",
        f"- Successful records: **{result['successful_records']}**",
        f"- Failed records: **{result['failed_records']}**",
        f"- Expected direct API cost: **${result['expected_api_cost_usd']:.2f}**",
        "",
        "## Judge counts",
        "",
        "| Judge | Calls | Languages |",
        "|---|---:|---|",
    ]

    for judge_id, count in result["judge_counts"].items():
        langs = ", ".join(result["languages_by_judge"][judge_id])
        lines.append(f"| {judge_id} | {count} | {langs} |")

    if result["metadata_warnings"]:
        lines.extend(
            [
                "",
                "## Metadata warning",
                "",
            ]
        )
        for warning in result["metadata_warnings"]:
            lines.append(f"- {warning}")

    lines.extend(
        [
            "",
            "## Integrity checks",
            "",
            "- Structured judgment records: **PASS**",
            "- Zero failed smoke records: **PASS**",
            "- Exact provider/model identity: **PASS**",
            "- Prompt version: **PASS**",
            "- Gold-label non-leakage from stored smoke artifact: **NOT AUDITABLE**",
            "- Raw responses preserved: **PASS**",
            "- Usage metadata captured: **PASS**",
            "- Tools/web/retrieval disabled: **PASS**",
            "- Scientific accuracy claim: **NOT COMPUTED**",
            "",
        ]
    )

    md_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    try:
        if Path.cwd().resolve() != PROJECT_ROOT.resolve():
            fail(
                "Run from project root:\n"
                f"{PROJECT_ROOT}"
            )

        result = audit()
        write_report(result)

        print("=" * 70)
        print("BASELINE SMOKE INDEPENDENT AUDIT COMPLETE")
        print("=" * 70)
        print(f"Successful records: {result['successful_records']}")
        print(f"Failed records    : {result['failed_records']}")
        print(f"Judge counts      : {result['judge_counts']}")
        print(f"Manifest          : {result['manifest']}")
        print(f"JSONL             : {result['jsonl']}")
        if result["metadata_warnings"]:
            print()
            print("Metadata warning:")
            for warning in result["metadata_warnings"]:
                print(f"  - {warning}")
        print()
        print("Accuracy computed: NO")
        print("Independent audit: PASS")
        print("=" * 70)

        return 0

    except Exception as exc:
        print("=" * 70)
        print("BASELINE SMOKE INDEPENDENT AUDIT FAILED")
        print("=" * 70)
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
