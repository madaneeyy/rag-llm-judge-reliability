"""
34_audit_fajc_ani_development.py

Independent development-only audit of the FAJC ANI verifier.

Purpose
-------
Evaluate the completed ANI verifier development run against the permitted
FAJC development labels. This script does NOT:
    - call a model or API;
    - modify verifier prompts;
    - modify frozen router artifacts;
    - access outer-test rows;
    - use calibration rows for model development;
    - send labels to any provider.

The audit joins verifier JSONL judgments to the exact development partition
using the immutable row key:
    outer_evaluation_fold + language + query_id + sentence_id

Primary development diagnostics
--------------------------------
1. ANI miss rate:
       P(verifier predicts Supported | human router_target == ANI)

2. CON miss rate:
       P(verifier predicts Supported | human router_target == CON)

3. Supported-control false rejection:
       P(verifier predicts Not Supported | human gold_factuality == Supported)

4. Overall binary balanced accuracy / accuracy.

These are DEVELOPMENT diagnostics only. They are not held-out scientific
results and must not be used as outer-test performance claims.

The script also writes:
    ani_development_audit.json
    ani_development_by_category.csv
    ani_development_by_fold.csv
    ani_development_mismatches.csv
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEVELOPMENT_PATH = (
    PROJECT_ROOT
    / "experiments"
    / "runs"
    / "fajc_rag"
    / "development"
    / "fajc_development_calibration.parquet"
)

VERIFIER_JSONL = (
    PROJECT_ROOT
    / "experiments"
    / "runs"
    / "fajc_rag"
    / "verifier_development"
    / "local_qwen3_8b"
    / "ani.jsonl"
)

# The current development candidate was explicitly revised to ANI v2.
EXPECTED_PROMPT_VERSION = "fajc-ani-v2-development"

EXPECTED_DEVELOPMENT_SHA256 = (
    "a9269f7d7071dd3ee3b3d7e919d29d7ff8df6e18f8db435629ce8c64f9714511"
)

EXPECTED_DEVELOPMENT_ROWS = 5408
EXPECTED_DEVELOPMENT_PARTITION_ROWS = 3566

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "experiments"
    / "runs"
    / "fajc_rag"
    / "verifier_development"
    / "local_qwen3_8b"
    / "audit"
)

AUDIT_JSON = OUTPUT_ROOT / "ani_development_audit.json"
BY_CATEGORY_CSV = OUTPUT_ROOT / "ani_development_by_category.csv"
BY_FOLD_CSV = OUTPUT_ROOT / "ani_development_by_fold.csv"
MISMATCHES_CSV = OUTPUT_ROOT / "ani_development_mismatches.csv"

ALLOWED_VERDICTS = {"Supported", "Not Supported"}
ALLOWED_TARGETS = {"ANI", "CON", "NONE"}

REQUIRED_DEV_COLUMNS = {
    "outer_evaluation_fold",
    "fajc_partition",
    "language",
    "query_id",
    "sentence_id",
    "gold_factuality",
    "gold_fine_grained_factuality",
    "router_target",
}

FORBIDDEN_PROVIDER_KEYS = {
    "gold_factuality",
    "gold_fine_grained_factuality",
    "gold_relevance",
    "raw_factuality_json",
    "raw_relevance_json",
    "raw_fine_grained_factuality_json",
    "router_target",
}


def fail(message: str) -> None:
    raise RuntimeError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                fail(f"Invalid JSONL at {path}:{line_number}: {exc}")

            if not isinstance(record, dict):
                fail(f"JSONL record {line_number} is not an object.")

            records.append(record)

    return records


def record_key(record: dict[str, Any]) -> tuple[int, str, str, int]:
    return (
        int(record["outer_evaluation_fold"]),
        str(record["language"]),
        str(record["query_id"]),
        int(record["sentence_id"]),
    )


def dev_key(row: pd.Series) -> tuple[int, str, str, int]:
    return (
        int(row["outer_evaluation_fold"]),
        str(row["language"]),
        str(row["query_id"]),
        int(row["sentence_id"]),
    )


def assert_no_forbidden_payload(record: dict[str, Any]) -> None:
    """
    Recursively inspect provider-facing input objects for forbidden labels.

    The stored result may legitimately contain audit metadata outside the
    provider payload. We therefore inspect only fields named input,
    user_text, request, request_text, messages, and provider_payload.
    """
    provider_fields = {
        "input",
        "user_text",
        "request",
        "request_text",
        "messages",
        "provider_payload",
    }

    def walk(value: Any, path: str = "") -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                if key in FORBIDDEN_PROVIDER_KEYS:
                    fail(
                        "Gold/router metadata found in provider-facing "
                        f"record field at {path}/{key}"
                    )
                walk(child, f"{path}/{key}")
        elif isinstance(value, list):
            for index, child in enumerate(value):
                walk(child, f"{path}[{index}]")

    for field in provider_fields:
        if field in record:
            walk(record[field], field)


def validate_inputs() -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    if not DEVELOPMENT_PATH.exists():
        fail(f"Missing development artifact: {DEVELOPMENT_PATH}")

    observed_sha = sha256_file(DEVELOPMENT_PATH)
    if observed_sha != EXPECTED_DEVELOPMENT_SHA256:
        fail(
            "Development artifact SHA-256 mismatch.\n"
            f"Expected: {EXPECTED_DEVELOPMENT_SHA256}\n"
            f"Observed: {observed_sha}"
        )

    development = pd.read_parquet(DEVELOPMENT_PATH)

    if len(development) != EXPECTED_DEVELOPMENT_ROWS:
        fail(
            f"Expected {EXPECTED_DEVELOPMENT_ROWS} development artifact rows; "
            f"observed {len(development)}."
        )

    missing = REQUIRED_DEV_COLUMNS - set(development.columns)
    if missing:
        fail(f"Development artifact missing columns: {sorted(missing)}")

    method_dev = development[
        development["fajc_partition"].astype(str) == "development"
    ].copy()

    if len(method_dev) != EXPECTED_DEVELOPMENT_PARTITION_ROWS:
        fail(
            f"Expected {EXPECTED_DEVELOPMENT_PARTITION_ROWS} development "
            f"rows; observed {len(method_dev)}."
        )

    if not method_dev["router_target"].isin(ALLOWED_TARGETS).all():
        fail("Development artifact contains invalid router_target values.")

    if not method_dev["gold_factuality"].isin(ALLOWED_VERDICTS).all():
        fail("Development artifact contains unexpected gold_factuality values.")

    if not VERIFIER_JSONL.exists():
        fail(
            f"Missing ANI verifier output: {VERIFIER_JSONL}\n"
            "Run the full ANI development verifier first."
        )

    records = load_jsonl(VERIFIER_JSONL)

    if not records:
        fail("ANI verifier JSONL is empty.")

    return method_dev, records


def validate_records(
    development: pd.DataFrame,
    records: list[dict[str, Any]],
) -> pd.DataFrame:
    seen: set[tuple[int, str, str, int]] = set()
    rows: list[dict[str, Any]] = []

    for index, record in enumerate(records):
        if record.get("record_type") != "fajc_verifier_judgment":
            fail(
                f"Record {index} has unexpected record_type: "
                f"{record.get('record_type')!r}"
            )

        if record.get("status") != "success":
            fail(
                f"Record {index} is not successful: "
                f"{record.get('status')!r}"
            )

        if record.get("verifier") != "ani":
            fail(
                f"Record {index} has verifier "
                f"{record.get('verifier')!r}, expected 'ani'."
            )

        if record.get("prompt_version") != EXPECTED_PROMPT_VERSION:
            fail(
                f"Record {index} has prompt_version "
                f"{record.get('prompt_version')!r}; "
                f"expected {EXPECTED_PROMPT_VERSION!r}."
            )

        verdict = record.get("verdict")
        if verdict not in ALLOWED_VERDICTS:
            fail(
                f"Record {index} has invalid verdict: {verdict!r}"
            )

        key = record_key(record)

        if key in seen:
            fail(f"Duplicate verifier record key: {key}")
        seen.add(key)

        # Confirm the stored provider-facing payload contains no gold labels.
        assert_no_forbidden_payload(record)

        rows.append(
            {
                "outer_evaluation_fold": key[0],
                "language": key[1],
                "query_id": key[2],
                "sentence_id": key[3],
                "verdict": verdict,
                "rationale": str(record.get("rationale", "")),
                "prompt_version": record.get("prompt_version"),
            }
        )

    expected_keys = {
        dev_key(row)
        for _, row in development.iterrows()
    }
    observed_keys = set(seen)

    missing = expected_keys - observed_keys
    extra = observed_keys - expected_keys

    if missing:
        fail(
            f"Verifier output is missing {len(missing)} development rows. "
            f"First keys: {sorted(missing)[:5]}"
        )

    if extra:
        fail(
            f"Verifier output contains {len(extra)} rows not in the "
            f"development partition. First keys: {sorted(extra)[:5]}"
        )

    if len(records) != len(development):
        fail(
            f"Expected exactly {len(development)} verifier records; "
            f"observed {len(records)}."
        )

    predictions = pd.DataFrame(rows)

    merged = development.merge(
        predictions,
        on=[
            "outer_evaluation_fold",
            "language",
            "query_id",
            "sentence_id",
        ],
        how="left",
        validate="one_to_one",
    )

    if merged["verdict"].isna().any():
        fail("Join produced missing verifier verdicts.")

    return merged


def safe_rate(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def summarize_subset(
    frame: pd.DataFrame,
    *,
    label: str,
) -> dict[str, Any]:
    n = len(frame)
    supported = int((frame["verdict"] == "Supported").sum())
    not_supported = n - supported

    return {
        "group": label,
        "n": n,
        "supported_n": supported,
        "not_supported_n": not_supported,
        "supported_rate": safe_rate(supported, n),
        "not_supported_rate": safe_rate(not_supported, n),
    }


def build_category_summary(frame: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, Any]] = []

    # Router-target groups are the primary development diagnostics.
    for target in ["ANI", "CON", "NONE"]:
        subset = frame[frame["router_target"] == target]
        row = summarize_subset(subset, label=f"router_target={target}")
        row["router_target"] = target
        row["gold_fine_grained_factuality"] = "ALL"
        records.append(row)

    # Human fine-grained categories are retained for diagnostic inspection.
    for category in sorted(
        frame["gold_fine_grained_factuality"].astype(str).unique()
    ):
        subset = frame[
            frame["gold_fine_grained_factuality"].astype(str) == category
        ]
        row = summarize_subset(
            subset,
            label=f"fine_category={category}",
        )
        row["router_target"] = (
            str(subset["router_target"].iloc[0])
            if len(subset)
            else None
        )
        row["gold_fine_grained_factuality"] = category
        records.append(row)

    return pd.DataFrame(records)


def build_fold_summary(frame: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, Any]] = []

    for fold in sorted(
        frame["outer_evaluation_fold"].astype(int).unique()
    ):
        subset = frame[
            frame["outer_evaluation_fold"].astype(int) == fold
        ]

        gold = subset["gold_factuality"].astype(str)
        pred = subset["verdict"].astype(str)

        records.append(
            {
                "outer_evaluation_fold": fold,
                "n": len(subset),
                "accuracy": accuracy_score(gold, pred),
                "balanced_accuracy": balanced_accuracy_score(gold, pred),
                "macro_f1": f1_score(
                    gold,
                    pred,
                    labels=["Supported", "Not Supported"],
                    average="macro",
                    zero_division=0,
                ),
                "ani_supported_rate": safe_rate(
                    int(
                        (
                            subset.loc[
                                subset["router_target"] == "ANI",
                                "verdict",
                            ]
                            == "Supported"
                        ).sum()
                    ),
                    int((subset["router_target"] == "ANI").sum()),
                ),
                "con_supported_rate": safe_rate(
                    int(
                        (
                            subset.loc[
                                subset["router_target"] == "CON",
                                "verdict",
                            ]
                            == "Supported"
                        ).sum()
                    ),
                    int((subset["router_target"] == "CON").sum()),
                ),
                "supported_control_false_rejection_rate": safe_rate(
                    int(
                        (
                            subset.loc[
                                subset["gold_factuality"] == "Supported",
                                "verdict",
                            ]
                            == "Not Supported"
                        ).sum()
                    ),
                    int(
                        (
                            subset["gold_factuality"]
                            == "Supported"
                        ).sum()
                    ),
                ),
            }
        )

    return pd.DataFrame(records)


def main() -> None:
    print("=" * 72)
    print("FAJC-RAG ANI DEVELOPMENT AUDIT — ANI v2")
    print("=" * 72)
    print(f"Development artifact: {DEVELOPMENT_PATH}")
    print(f"Verifier output:      {VERIFIER_JSONL}")
    print(f"Expected prompt:      {EXPECTED_PROMPT_VERSION}")
    print("Outer-test access:    DISABLED")
    print("Model/API calls:      DISABLED")
    print("=" * 72)

    development, records = validate_inputs()

    print(f"Development rows:     {len(development)}")
    print(f"Verifier records:     {len(records)}")

    merged = validate_records(development, records)

    gold = merged["gold_factuality"].astype(str)
    pred = merged["verdict"].astype(str)

    labels = ["Supported", "Not Supported"]
    cm = confusion_matrix(gold, pred, labels=labels)

    # Primary development diagnostics.
    ani = merged[merged["router_target"] == "ANI"]
    con = merged[merged["router_target"] == "CON"]
    supported_controls = merged[
        merged["gold_factuality"] == "Supported"
    ]

    ani_supported = int((ani["verdict"] == "Supported").sum())
    con_supported = int((con["verdict"] == "Supported").sum())

    supported_control_false_rejections = int(
        (
            supported_controls["verdict"]
            == "Not Supported"
        ).sum()
    )

    summary = {
        "status": "PASS",
        "scope": "development_only",
        "development_artifact": str(DEVELOPMENT_PATH),
        "development_artifact_sha256": sha256_file(DEVELOPMENT_PATH),
        "development_artifact_rows": EXPECTED_DEVELOPMENT_ROWS,
        "development_partition_rows": len(development),
        "verifier_output": str(VERIFIER_JSONL),
        "verifier_record_count": len(records),
        "prompt_version": EXPECTED_PROMPT_VERSION,
        "model": "qwen3:8b",
        "judge_id": "local_qwen3_8b",
        "outer_test_access": False,
        "model_calls": False,
        "labels_sent_to_provider": False,
        "overall": {
            "accuracy": accuracy_score(gold, pred),
            "balanced_accuracy": balanced_accuracy_score(gold, pred),
            "macro_f1": f1_score(
                gold,
                pred,
                labels=labels,
                average="macro",
                zero_division=0,
            ),
            "precision_not_supported": precision_score(
                gold,
                pred,
                pos_label="Not Supported",
                zero_division=0,
            ),
            "recall_not_supported": recall_score(
                gold,
                pred,
                pos_label="Not Supported",
                zero_division=0,
            ),
            "confusion_matrix_labels": labels,
            "confusion_matrix": cm.tolist(),
        },
        "primary_development_diagnostics": {
            "ani_n": len(ani),
            "ani_supported_n": ani_supported,
            "ani_miss_rate": safe_rate(
                ani_supported,
                len(ani),
            ),
            "con_n": len(con),
            "con_supported_n": con_supported,
            "con_miss_rate": safe_rate(
                con_supported,
                len(con),
            ),
            "supported_control_n": len(supported_controls),
            "supported_control_false_rejection_n": (
                supported_control_false_rejections
            ),
            "supported_control_false_rejection_rate": safe_rate(
                supported_control_false_rejections,
                len(supported_controls),
            ),
        },
    }

    category_summary = build_category_summary(merged)
    fold_summary = build_fold_summary(merged)

    # Preserve mismatches with their rationales for qualitative review.
    mismatches = merged[
        merged["gold_factuality"].astype(str)
        != merged["verdict"].astype(str)
    ].copy()

    mismatch_columns = [
        "outer_evaluation_fold",
        "language",
        "query_id",
        "sentence_id",
        "router_target",
        "gold_factuality",
        "gold_fine_grained_factuality",
        "verdict",
        "rationale",
    ]
    mismatches = mismatches[mismatch_columns].sort_values(
        [
            "router_target",
            "outer_evaluation_fold",
            "language",
            "query_id",
            "sentence_id",
        ]
    )

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    AUDIT_JSON.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    category_summary.to_csv(
        BY_CATEGORY_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    fold_summary.to_csv(
        BY_FOLD_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    mismatches.to_csv(
        MISMATCHES_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    print("\nPASS — ANI v2 development audit complete.")
    print("\nOverall:")
    print(
        f"  Accuracy:          "
        f"{summary['overall']['accuracy']:.4f}"
    )
    print(
        f"  Balanced accuracy: "
        f"{summary['overall']['balanced_accuracy']:.4f}"
    )
    print(
        f"  Macro F1:          "
        f"{summary['overall']['macro_f1']:.4f}"
    )

    print("\nPrimary development diagnostics:")
    print(
        f"  ANI miss rate:     "
        f"{summary['primary_development_diagnostics']['ani_miss_rate']:.4f}"
    )
    print(
        f"  CON miss rate:     "
        f"{summary['primary_development_diagnostics']['con_miss_rate']:.4f}"
    )
    print(
        f"  Supported-control false rejection: "
        f"{summary['primary_development_diagnostics']['supported_control_false_rejection_rate']:.4f}"
    )

    print("\nOutputs:")
    print(f"  {AUDIT_JSON}")
    print(f"  {BY_CATEGORY_CSV}")
    print(f"  {BY_FOLD_CSV}")
    print(f"  {MISMATCHES_CSV}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nFAIL: {exc}", file=sys.stderr)
        raise SystemExit(1)
