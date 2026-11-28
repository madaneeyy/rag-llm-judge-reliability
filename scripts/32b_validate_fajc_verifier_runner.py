"""
32b_validate_fajc_verifier_runner.py

Offline validation for script 33.

No model/API calls.
No modification of project artifacts.
No outer-test access.

This validator checks that the FAJC verifier development runner contains
the required safety and execution components.
"""

from __future__ import annotations

import ast
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parent
    / "33_run_fajc_verifier_development.py"
)


EXPECTED_ANI_PROMPT_VERSION = (
    "fajc-ani-v2-development"
)

EXPECTED_CON_PROMPT_VERSION = (
    "fajc-con-v0-development"
)


def fail(message: str) -> None:
    raise RuntimeError(message)


def main() -> None:

    # ---------------------------------------------------------------
    # Runner existence
    # ---------------------------------------------------------------

    if not SCRIPT.exists():
        fail(
            f"Missing runner: {SCRIPT}"
        )

    text = SCRIPT.read_text(
        encoding="utf-8"
    )

    # ---------------------------------------------------------------
    # Syntax validation
    # ---------------------------------------------------------------

    try:
        ast.parse(text)
    except SyntaxError as exc:
        fail(
            f"Runner has invalid Python syntax: {exc}"
        )

    # ---------------------------------------------------------------
    # Required runner components
    # ---------------------------------------------------------------

    required = [
        "EXPECTED_DEVELOPMENT_SHA256",
        "EXPECTED_DEVELOPMENT_ROWS",
        "ANI_PROMPT_VERSION",
        "CON_PROMPT_VERSION",
        "RESPONSE_SCHEMA",
        "parse_context",
        "call_qwen",
        "validate_development_artifact",
        "smoke_selection",
        "run_verifier",
        "assert_no_gold_payload",
    ]

    for name in required:

        if name not in text:
            fail(
                f"Missing required runner component: {name}"
            )

    # ---------------------------------------------------------------
    # Exact prompt-version checks
    #
    # ANI was intentionally revised through development to v2.
    # CON remains v0.
    # ---------------------------------------------------------------

    if (
        EXPECTED_ANI_PROMPT_VERSION
        not in text
    ):
        fail(
            "Runner does not contain the expected "
            f"ANI prompt version: "
            f"{EXPECTED_ANI_PROMPT_VERSION}"
        )

    if (
        EXPECTED_CON_PROMPT_VERSION
        not in text
    ):
        fail(
            "Runner does not contain the expected "
            f"CON prompt version: "
            f"{EXPECTED_CON_PROMPT_VERSION}"
        )

    # ---------------------------------------------------------------
    # Make sure the old ANI version is not being used.
    # ---------------------------------------------------------------

    if (
        "fajc-ani-v0-development"
        in text
    ):
        fail(
            "Runner still contains the old ANI prompt version "
            "'fajc-ani-v0-development'."
        )

    # ---------------------------------------------------------------
    # Development artifact identity
    # ---------------------------------------------------------------

    expected_sha = (
        "a9269f7d7071dd3ee3b3d7e919d29d7ff8df6e18f8db435629ce8c64f9714511"
    )

    if expected_sha not in text:
        fail(
            "Expected development artifact SHA-256 is missing."
        )

    if "EXPECTED_DEVELOPMENT_ROWS" not in text:
        fail(
            "Development row-count check is missing."
        )

    # ---------------------------------------------------------------
    # Gold-label safety markers
    # ---------------------------------------------------------------

    forbidden_runtime_markers = [
        "gold_factuality",
        "gold_fine_grained_factuality",
        "gold_relevance",
        "raw_factuality_json",
        "router_target",
    ]

    for marker in forbidden_runtime_markers:

        if marker not in text:
            fail(
                "Expected safety marker missing: "
                f"{marker}"
            )

    # These fields are permitted inside safety checks and smoke
    # selection. They must not be included in provider payloads.

    if (
        "assert_no_gold_payload"
        not in text
    ):
        fail(
            "Missing provider-payload gold-leakage guard."
        )

    # ---------------------------------------------------------------
    # Partition safety
    # ---------------------------------------------------------------

    if "fajc_partition" not in text:
        fail(
            "Missing FAJC partition safety check."
        )

    if (
        "development" not in text
        or "calibration" not in text
    ):
        fail(
            "Missing development/calibration partition handling."
        )

    # ---------------------------------------------------------------
    # Explicit provider-safety declarations
    # ---------------------------------------------------------------

    if (
        'gold_labels_sent_to_provider": False'
        not in text
    ):
        fail(
            "Missing explicit gold-label transmission declaration."
        )

    if (
        'outer_test_rows_sent_to_provider": False'
        not in text
    ):
        fail(
            "Missing explicit outer-test transmission declaration."
        )

    if (
        'calibration_rows_sent_to_provider": False'
        not in text
    ):
        fail(
            "Missing explicit calibration transmission declaration."
        )

    if (
        'router_artifacts_modified": False'
        not in text
    ):
        fail(
            "Missing router immutability declaration."
        )

    if (
        'outer_test_labels_used": False'
        not in text
    ):
        fail(
            "Missing outer-test label safety declaration."
        )

    # ---------------------------------------------------------------
    # Context parser safety
    # ---------------------------------------------------------------

    if "json.loads" not in text:
        fail(
            "Missing JSON context decoding."
        )

    if (
        'passage.get("text")'
        not in text
    ):
        fail(
            "Missing context passage 'text' extraction."
        )

    if (
        "list[str]"
        not in text
    ):
        fail(
            "Missing normalized list[str] context representation."
        )

    # ---------------------------------------------------------------
    # Checkpointing
    # ---------------------------------------------------------------

    if "os.fsync" not in text:
        fail(
            "Missing flush+fsync checkpointing."
        )

    # ---------------------------------------------------------------
    # Smoke mode
    # ---------------------------------------------------------------

    if "--smoke" not in text:
        fail(
            "Missing smoke mode."
        )

    # ---------------------------------------------------------------
    # Qwen safety configuration
    # ---------------------------------------------------------------

    if 'MODEL = "qwen3:8b"' not in text:
        fail(
            "Expected Qwen3-8B model configuration missing."
        )

    if "THINK = False" not in text:
        fail(
            "Expected think=False configuration missing."
        )

    if "TEMPERATURE = 0" not in text:
        fail(
            "Expected temperature=0 configuration missing."
        )

    if "SEED = 42" not in text:
        fail(
            "Expected seed=42 configuration missing."
        )

    # ---------------------------------------------------------------
    # No outer-test execution path
    # ---------------------------------------------------------------

    if (
        "outer_test" not in text
        and "outer-test" not in text
    ):
        fail(
            "Runner does not contain explicit outer-test safety handling."
        )

    # ---------------------------------------------------------------
    # Final result
    # ---------------------------------------------------------------

    print(
        "FAJC verifier runner static validation: PASS"
    )

    print(
        f"Runner: {SCRIPT}"
    )

    print(
        f"ANI prompt: {EXPECTED_ANI_PROMPT_VERSION}"
    )

    print(
        f"CON prompt: {EXPECTED_CON_PROMPT_VERSION}"
    )


if __name__ == "__main__":
    main()