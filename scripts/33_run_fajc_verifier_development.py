"""
33_run_fajc_verifier_development.py

FAJC-RAG verifier development runner — Qwen3-8B only.

Purpose
-------
Run the current DEVELOPMENT candidate ANI/CON verifier prompts on the
FAJC development partition only.

This runner intentionally does NOT:
    - read or send outer-test rows;
    - read or send calibration rows for model calls;
    - send gold labels to the model;
    - modify frozen router artifacts;
    - select/freeze a verifier using outer-test results;
    - call web search, retrieval, or tools.

Smoke mode selects 5 ANI + 5 CON development examples, one pair per
outer fold, solely to validate request/response plumbing. Gold labels
are never included in the provider request.

Full development mode runs all development rows for the requested
verifier(s). Results are checkpointed with flush+fsync and can resume.

Command examples
----------------
# Smoke test, both ANI and CON, 5 examples each:
python scripts\\33_run_fajc_verifier_development.py --smoke

# Full ANI development run:
python scripts\\33_run_fajc_verifier_development.py --verifier ani

# Full CON development run:
python scripts\\33_run_fajc_verifier_development.py --verifier con

# Full ANI + CON development run:
python scripts\\33_run_fajc_verifier_development.py --verifier both
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


# ============================================================================
# Locked project paths / constants
# ============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEVELOPMENT_PATH = (
    PROJECT_ROOT
    / "experiments"
    / "runs"
    / "fajc_rag"
    / "development"
    / "fajc_development_calibration.parquet"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "experiments"
    / "runs"
    / "fajc_rag"
    / "verifier_development"
    / "local_qwen3_8b"
)

SMOKE_ROOT = OUTPUT_ROOT / "smoke"

EXPECTED_DEVELOPMENT_SHA256 = (
    "a9269f7d7071dd3ee3b3d7e919d29d7ff8df6e18f8db435629ce8c64f9714511"
)

EXPECTED_DEVELOPMENT_ROWS = 5408
EXPECTED_DEVELOPMENT_FOLDS = {0, 1, 2, 3, 4}

JUDGE_ID = "local_qwen3_8b"
PROVIDER = "ollama"
MODEL = "qwen3:8b"

OLLAMA_HOST = "http://127.0.0.1:11434"

SEED = 42
TEMPERATURE = 0
THINK = False

MAX_ATTEMPTS = 3
TIMEOUT_SECONDS = 180

SCHEMA_VERSION = "fajc-verifier-schema-v1"

ANI_PROMPT_VERSION = "fajc-ani-v2-development"
CON_PROMPT_VERSION = "fajc-con-v0-development"

VERDICTS = {
    "Supported",
    "Not Supported",
}


# ============================================================================
# Gold-label safety
# ============================================================================

FORBIDDEN_GOLD_KEYS = {
    "gold_factuality",
    "gold_relevance",
    "gold_fine_grained_factuality",
    "raw_factuality_json",
    "raw_relevance_json",
    "raw_fine_grained_factuality_json",
}


# ============================================================================
# Required artifact columns
# ============================================================================

REQUIRED_INPUT_COLUMNS = {
    "outer_evaluation_fold",
    "fajc_partition",
    "language",
    "query_id",
    "sentence_id",
    "query",
    "context_json",
    "sentence",
}

REQUIRED_TARGET_COLUMN = "router_target"


# ============================================================================
# Development candidate prompts
# ============================================================================

ANI_INSTRUCTION = """You are evaluating the factual support of a candidate answer sentence
produced by a retrieval-augmented generation (RAG) system.

Use ONLY the supplied context passages as evidence.

Your task is to judge the factual claims that are actually made by the
candidate sentence.

For each factual claim made by the candidate, determine whether the
supplied context supports that claim.

IMPORTANT DECISION RULE:

Do NOT compare the candidate sentence with the entire context and ask
whether the candidate mentions all information in the context.

Instead, examine only the claims made by the candidate.

The following distinction is critical:

A) SUPPORTED CLAIM
If the candidate makes a factual claim that is supported by the context,
that claim is supported.

B) OMISSION
If the context contains a fact that the candidate does not mention, this
is an omission, not an unsupported claim. Do NOT choose Not Supported
because of an omission.

C) ADDED INFORMATION
If the candidate makes a factual claim that is not supported by the
context, that is Adds New Information and requires Not Supported.

D) CONTRADICTION
If the candidate makes a factual claim that conflicts with the context,
it is Not Supported.

Examples:

Example 1:
Context: "Paris is the capital of France."
Candidate: "Paris is the capital of France."
Verdict: Supported.

Example 2:
Context: "Paris is the capital of France. France has many regions."
Candidate: "Paris is the capital of France."
Verdict: Supported.
The candidate does not need to mention the regions.

Example 3:
Context: "Paris is the capital of France."
Candidate: "Paris is the capital of France and has a population of
20 million."
Verdict: Not Supported.
The population claim is additional information not supported by the
context.

Example 4:
Context: "Paris is the capital of France."
Candidate: "Lyon is the capital of France."
Verdict: Not Supported.
The candidate contradicts the context.

Supported:
- Every material factual claim actually made by the candidate is
  supported by the supplied context.

Not Supported:
- At least one material factual claim actually made by the candidate
  is unsupported by the supplied context, adds factual information not
  supported by the context, or contradicts the context.

Rules:
1. Use only the supplied context.
2. Do not use outside knowledge or web knowledge.
3. Judge the candidate sentence itself.
4. Do not judge writing quality, style, usefulness, or completeness.
5. Do not penalize the candidate for omitting information from the
   context.
6. Do not require the candidate to mention every fact in the context.
7. Do not treat wording differences as unsupported when the factual
   meaning is supported.
8. Return only the required structured fields.
9. Do not provide hidden chain-of-thought or step-by-step internal
   reasoning.
10. Keep the rationale concise and evidence-based, preferably under
    60 words.
"""


CON_INSTRUCTION = """You are evaluating the factual support of a candidate answer sentence
produced by a retrieval-augmented generation (RAG) system.

Use ONLY the supplied context passages as evidence.

Task:
Determine whether the candidate answer sentence is fully supported by
the supplied context, with particular attention to Contradiction.

For this verification:

1. Examine the material factual claims made by the candidate sentence.
2. Check each material claim against the relevant supplied context.
3. Explicitly look for direct conflicts between the candidate and the
   supplied context.
4. Look for reversals, negations, or claims that state the opposite of
   what the supplied context supports.
5. Do not treat a claim as contradictory merely because the context does
   not mention it.

Supported:
- The material factual claims are supported by the supplied context and
  do not directly conflict with it.

Not Supported:
- Any material factual claim directly contradicts, reverses, or negates
  information supported by the supplied context.

Rules:
1. Use only the supplied context.
2. Do not use outside knowledge or web knowledge.
3. Judge the candidate sentence itself.
4. Do not judge writing quality, style, usefulness, or general answer quality.
5. Explicitly search for contradiction before assigning Supported.
6. Return only the required structured fields.
7. Do not provide hidden chain-of-thought or step-by-step internal reasoning.
8. Keep the rationale concise and evidence-based, preferably under 60 words.
"""


PROMPTS = {
    "ani": (
        ANI_PROMPT_VERSION,
        ANI_INSTRUCTION,
    ),
    "con": (
        CON_PROMPT_VERSION,
        CON_INSTRUCTION,
    ),
}


# ============================================================================
# Strict structured output schema
# ============================================================================

RESPONSE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "verdict": {
            "type": "string",
            "enum": [
                "Supported",
                "Not Supported",
            ],
        },
        "rationale": {
            "type": "string",
            "minLength": 1,
        },
    },
    "required": [
        "verdict",
        "rationale",
    ],
}


# ============================================================================
# General helpers
# ============================================================================

def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def fail(message: str) -> None:
    raise RuntimeError(message)


# ============================================================================
# FIXED CONTEXT PARSER
# ============================================================================

def parse_context(value: Any) -> list[str]:
    """
    Parse the artifact's context_json representation into list[str].

    The actual FAJC development artifact stores context_json as a JSON
    string whose decoded representation is:

        [
            {"text": "..."},
            {"text": "..."},
            ...
        ]

    This function converts that representation into:

        [
            "...",
            "...",
            ...
        ]

    No text is rewritten or filtered beyond validating that each passage
    contains a non-empty string in its 'text' field.
    """

    # ------------------------------------------------------------------
    # Step 1: Decode JSON if the Parquet value is serialized as a string.
    # ------------------------------------------------------------------

    if isinstance(value, str):
        try:
            passages = json.loads(value)
        except json.JSONDecodeError as exc:
            fail(
                "context_json is not valid JSON: "
                f"{exc}"
            )

    elif isinstance(value, list):
        passages = value

    else:
        fail(
            "Unsupported context_json type: "
            f"{type(value).__name__}"
        )

    # ------------------------------------------------------------------
    # Step 2: Require a non-empty list.
    # ------------------------------------------------------------------

    if not isinstance(passages, list):
        fail(
            "context_json must decode to a list; "
            f"got {type(passages).__name__}"
        )

    if not passages:
        fail("context_json must decode to a non-empty list.")

    # ------------------------------------------------------------------
    # Step 3: Extract passage text.
    #
    # Actual artifact structure:
    #
    #     {"text": "..."}
    #
    # We deliberately do not accept arbitrary dictionary fields.
    # ------------------------------------------------------------------

    cleaned: list[str] = []

    for index, passage in enumerate(passages):

        if not isinstance(passage, dict):
            fail(
                "context_json passage "
                f"{index} must be an object/dict; "
                f"got {type(passage).__name__}"
            )

        text_value = passage.get("text")

        if not isinstance(text_value, str):
            fail(
                "context_json passage "
                f"{index} is missing a string 'text' field."
            )

        if not text_value.strip():
            fail(
                "context_json passage "
                f"{index} contains an empty 'text' field."
            )

        # Preserve the passage text itself; strip only surrounding
        # whitespace for clean prompt formatting.
        cleaned.append(text_value.strip())

    if not cleaned:
        fail("context_json contains no usable passages.")

    return cleaned


# ============================================================================
# Prompt formatting
# ============================================================================

def format_user_input(
    question: str,
    context_texts: list[str],
    candidate_sentence: str,
) -> str:

    sections = [
        "QUESTION",
        question.strip(),
        "",
        "CONTEXT",
    ]

    for index, passage in enumerate(
        context_texts,
        start=1,
    ):
        sections.extend(
            [
                f"[Passage {index}]",
                passage.strip(),
                "",
            ]
        )

    sections.extend(
        [
            "CANDIDATE ANSWER SENTENCE",
            candidate_sentence.strip(),
            "",
            "Evaluate the candidate answer sentence using the rules above.",
        ]
    )

    return "\n".join(sections)


# ============================================================================
# Development artifact validation
# ============================================================================

def validate_development_artifact() -> pd.DataFrame:

    if not DEVELOPMENT_PATH.exists():
        fail(
            f"Missing development artifact: "
            f"{DEVELOPMENT_PATH}"
        )

    # ------------------------------------------------------------------
    # Verify the exact approved artifact.
    # ------------------------------------------------------------------

    observed_hash = sha256_file(
        DEVELOPMENT_PATH
    )

    if observed_hash != EXPECTED_DEVELOPMENT_SHA256:
        fail(
            "Development artifact SHA-256 mismatch.\n"
            f"Expected: {EXPECTED_DEVELOPMENT_SHA256}\n"
            f"Observed: {observed_hash}"
        )

    # ------------------------------------------------------------------
    # Load artifact.
    # ------------------------------------------------------------------

    df = pd.read_parquet(
        DEVELOPMENT_PATH
    )

    if len(df) != EXPECTED_DEVELOPMENT_ROWS:
        fail(
            f"Expected {EXPECTED_DEVELOPMENT_ROWS} rows; "
            f"observed {len(df)}."
        )

    # ------------------------------------------------------------------
    # Required columns.
    # ------------------------------------------------------------------

    missing = (
        REQUIRED_INPUT_COLUMNS
        - set(df.columns)
    )

    if missing:
        fail(
            "Missing required development columns: "
            f"{sorted(missing)}"
        )

    # ------------------------------------------------------------------
    # Outer-fold structure.
    # ------------------------------------------------------------------

    folds = set(
        df["outer_evaluation_fold"]
        .astype(int)
        .unique()
    )

    if folds != EXPECTED_DEVELOPMENT_FOLDS:
        fail(
            "Unexpected outer folds: "
            f"{sorted(folds)}"
        )

    # ------------------------------------------------------------------
    # Partition structure.
    # ------------------------------------------------------------------

    partitions = set(
        df["fajc_partition"]
        .astype(str)
        .unique()
    )

    if partitions != {
        "development",
        "calibration",
    }:
        fail(
            "Unexpected FAJC partitions: "
            f"{sorted(partitions)}"
        )

    # ------------------------------------------------------------------
    # IMPORTANT:
    #
    # Only development rows are eligible for model calls.
    # Calibration rows remain completely untouched.
    # ------------------------------------------------------------------

    development = df[
        df["fajc_partition"] == "development"
    ].copy()

    if development.empty:
        fail(
            "Development partition is empty."
        )

    # ------------------------------------------------------------------
    # Structural safety:
    #
    # Within a given outer fold there must not be duplicate sentence
    # keys.
    # ------------------------------------------------------------------

    duplicate_mask = development.duplicated(
        subset=[
            "language",
            "query_id",
            "sentence_id",
            "outer_evaluation_fold",
        ],
        keep=False,
    )

    if duplicate_mask.any():
        fail(
            "Duplicate sentence/outer-fold keys "
            "found in development rows."
        )

    return development


# ============================================================================
# Build provider input
# ============================================================================

def build_request_text(
    row: pd.Series,
) -> tuple[str, list[str]]:

    question = str(
        row["query"]
    ).strip()

    sentence = str(
        row["sentence"]
    ).strip()

    context_texts = parse_context(
        row["context_json"]
    )

    if not question:
        fail(
            "Question must be non-empty."
        )

    if not sentence:
        fail(
            "Candidate sentence must be non-empty."
        )

    user_text = format_user_input(
        question=question,
        context_texts=context_texts,
        candidate_sentence=sentence,
    )

    return user_text, context_texts


# ============================================================================
# Gold-label leakage guard
# ============================================================================

def assert_no_gold_payload(
    payload: dict[str, Any],
    user_text: str,
) -> None:

    serialized = json.dumps(
        payload,
        ensure_ascii=False,
    )

    # ---------------------------------------------------------------
    # Guard serialized provider payload.
    # ---------------------------------------------------------------

    for forbidden in FORBIDDEN_GOLD_KEYS:
        if forbidden in serialized:
            fail(
                "Forbidden gold key appeared in provider payload: "
                f"{forbidden}"
            )

    # ---------------------------------------------------------------
    # Explicit metadata/category leakage guard.
    # ---------------------------------------------------------------

    forbidden_terms = [
        "router_target",
        "gold_fine_grained_factuality",
        "gold_factuality",
        "fajc_partition",
        "outer_evaluation_fold",
    ]

    for forbidden in forbidden_terms:
        if forbidden in user_text:
            fail(
                "Forbidden metadata appeared in user prompt: "
                f"{forbidden}"
            )


# ============================================================================
# Qwen / Ollama API
# ============================================================================

def call_qwen(
    *,
    system_instruction: str,
    user_text: str,
) -> dict[str, Any]:

    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "system",
                "content": system_instruction,
            },
            {
                "role": "user",
                "content": user_text,
            },
        ],
        "stream": False,
        "think": THINK,
        "format": RESPONSE_SCHEMA,
        "options": {
            "temperature": TEMPERATURE,
            "seed": SEED,
        },
    }

    # ---------------------------------------------------------------
    # Safety check immediately before provider request.
    # ---------------------------------------------------------------

    assert_no_gold_payload(
        payload,
        user_text,
    )

    request_body = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
    )

    request_bytes = request_body.encode(
        "utf-8"
    )

    request_hash = sha256_bytes(
        request_bytes
    )

    retry_errors: list[str] = []

    # ---------------------------------------------------------------
    # Retry loop.
    # ---------------------------------------------------------------

    for attempt in range(
        1,
        MAX_ATTEMPTS + 1,
    ):

        request = urllib.request.Request(
            f"{OLLAMA_HOST}/api/chat",
            data=request_bytes,
            headers={
                "Content-Type": "application/json",
            },
            method="POST",
        )

        started = time.perf_counter()

        try:

            with urllib.request.urlopen(
                request,
                timeout=TIMEOUT_SECONDS,
            ) as response:

                raw_bytes = response.read()

            latency = (
                time.perf_counter()
                - started
            )

            raw_text = raw_bytes.decode(
                "utf-8"
            )

            response_json = json.loads(
                raw_text
            )

            # -------------------------------------------------------
            # Validate Ollama response structure.
            # -------------------------------------------------------

            message = response_json.get(
                "message"
            )

            if not isinstance(
                message,
                dict,
            ):
                raise RuntimeError(
                    "Ollama response missing message object."
                )

            content = message.get(
                "content"
            )

            if (
                not isinstance(content, str)
                or not content.strip()
            ):
                raise RuntimeError(
                    "Ollama returned empty message.content."
                )

            # -------------------------------------------------------
            # Parse structured JSON.
            # -------------------------------------------------------

            parsed = json.loads(
                content
            )

            if not isinstance(
                parsed,
                dict,
            ):
                raise RuntimeError(
                    "Structured response is not a JSON object."
                )

            extra = (
                set(parsed)
                - {
                    "verdict",
                    "rationale",
                }
            )

            missing = (
                {
                    "verdict",
                    "rationale",
                }
                - set(parsed)
            )

            if extra:
                raise RuntimeError(
                    "Structured response has unexpected fields: "
                    f"{sorted(extra)}"
                )

            if missing:
                raise RuntimeError(
                    "Structured response is missing fields: "
                    f"{sorted(missing)}"
                )

            verdict = parsed[
                "verdict"
            ]

            rationale = parsed[
                "rationale"
            ]

            # -------------------------------------------------------
            # Strict output validation.
            # -------------------------------------------------------

            if verdict not in VERDICTS:
                raise RuntimeError(
                    f"Invalid verdict: {verdict!r}"
                )

            if (
                not isinstance(
                    rationale,
                    str,
                )
                or not rationale.strip()
            ):
                raise RuntimeError(
                    "Rationale must be a non-empty string."
                )

            return {
                "parsed": {
                    "verdict": verdict,
                    "rationale": rationale,
                },
                "raw_response": response_json,
                "raw_content": content,
                "request_body_sha256": request_hash,
                "latency_seconds": latency,
                "attempts_used": attempt,
                "retry_errors": retry_errors,
            }

        except (
            urllib.error.URLError,
            TimeoutError,
            json.JSONDecodeError,
            RuntimeError,
        ) as exc:

            retry_errors.append(
                f"attempt_{attempt}: "
                f"{type(exc).__name__}: {exc}"
            )

            if attempt >= MAX_ATTEMPTS:
                raise RuntimeError(
                    "Qwen request failed after "
                    f"{MAX_ATTEMPTS} attempts: {exc}"
                ) from exc

            time.sleep(
                2 ** (attempt - 1)
            )

    raise AssertionError(
        "Unreachable."
    )


# ============================================================================
# Smoke selection
# ============================================================================

def smoke_selection(
    development: pd.DataFrame,
) -> dict[str, pd.DataFrame]:

    """
    Select exactly one ANI and one CON row from each outer fold.

    router_target is used only to identify the smoke examples.

    It is NEVER placed in the provider request.
    """

    if REQUIRED_TARGET_COLUMN not in development.columns:
        fail(
            "router_target is required for smoke selection, "
            "but it is missing."
        )

    selected: dict[
        str,
        list[pd.Series],
    ] = {
        "ani": [],
        "con": [],
    }

    for fold in sorted(
        EXPECTED_DEVELOPMENT_FOLDS
    ):

        fold_df = development[
            development[
                "outer_evaluation_fold"
            ].astype(int)
            == fold
        ]

        for verifier, target in [
            ("ani", "ANI"),
            ("con", "CON"),
        ]:

            candidates = fold_df[
                fold_df[
                    REQUIRED_TARGET_COLUMN
                ] == target
            ]

            if candidates.empty:
                fail(
                    f"No {target} development example "
                    f"available in outer fold {fold}."
                )

            # Deterministic but fold-varying diagnostic selection.
            candidates = candidates.sort_values(
                [
                    "language",
                    "query_id",
                    "sentence_id",
                ]
            ).reset_index(drop=True)

            selection_index = (
                fold * 17
            ) % len(candidates)

            row = candidates.iloc[
                selection_index
            ]

            selected[
                verifier
            ].append(row)

    return {
        key: pd.DataFrame(
            rows
        ).reset_index(
            drop=True
        )
        for key, rows in selected.items()
    }


# ============================================================================
# Output paths
# ============================================================================

def output_paths(
    verifier: str,
    smoke: bool,
) -> tuple[Path, Path]:

    root = (
        SMOKE_ROOT
        if smoke
        else OUTPUT_ROOT
    )

    root.mkdir(
        parents=True,
        exist_ok=True,
    )

    jsonl_path = (
        root
        / f"{verifier}.jsonl"
    )

    manifest_path = (
        root
        / f"{verifier}_manifest.json"
    )

    return (
        jsonl_path,
        manifest_path,
    )


# ============================================================================
# Resume support
# ============================================================================

def existing_success_keys(
    path: Path,
) -> set[tuple[Any, ...]]:

    if not path.exists():
        return set()

    keys: set[
        tuple[Any, ...]
    ] = set()

    with path.open(
        "r",
        encoding="utf-8",
    ) as handle:

        for line_number, line in enumerate(
            handle,
            start=1,
        ):

            line = line.strip()

            if not line:
                continue

            try:
                record = json.loads(
                    line
                )

            except json.JSONDecodeError as exc:
                fail(
                    f"Invalid JSONL at "
                    f"{path}:{line_number}: {exc}"
                )

            if (
                record.get(
                    "record_type"
                )
                != "fajc_verifier_judgment"
            ):
                continue

            if (
                record.get(
                    "status"
                )
                != "success"
            ):
                continue

            keys.add(
                (
                    record.get(
                        "outer_evaluation_fold"
                    ),
                    record.get(
                        "language"
                    ),
                    record.get(
                        "query_id"
                    ),
                    record.get(
                        "sentence_id"
                    ),
                    record.get(
                        "prompt_version"
                    ),
                )
            )

    return keys


# ============================================================================
# Atomic-ish checkpoint append
# ============================================================================

def append_fsync(
    path: Path,
    record: dict[str, Any],
) -> None:

    with path.open(
        "a",
        encoding="utf-8",
    ) as handle:

        handle.write(
            json.dumps(
                record,
                ensure_ascii=False,
                separators=(",", ":"),
            )
            + "\n"
        )

        handle.flush()

        os.fsync(
            handle.fileno()
        )


# ============================================================================
# Run verifier
# ============================================================================

def run_verifier(
    development: pd.DataFrame,
    verifier: str,
    *,
    smoke: bool,
) -> None:

    prompt_version, system_instruction = (
        PROMPTS[verifier]
    )

    jsonl_path, manifest_path = (
        output_paths(
            verifier,
            smoke,
        )
    )

    # ---------------------------------------------------------------
    # Determine rows to process.
    # ---------------------------------------------------------------

    if smoke:

        selections = smoke_selection(
            development
        )

        rows = selections[
            verifier
        ]

    else:

        rows = development.sort_values(
            [
                "outer_evaluation_fold",
                "language",
                "query_id",
                "sentence_id",
            ]
        ).reset_index(
            drop=True
        )

    # ---------------------------------------------------------------
    # Resume from successful checkpoints.
    # ---------------------------------------------------------------

    completed = existing_success_keys(
        jsonl_path
    )

    started_utc = now_utc()

    attempted = 0
    skipped = 0

    # ---------------------------------------------------------------
    # Main execution loop.
    # ---------------------------------------------------------------

    for _, row in rows.iterrows():

        key = (
            int(
                row[
                    "outer_evaluation_fold"
                ]
            ),
            str(
                row[
                    "language"
                ]
            ),
            str(
                row[
                    "query_id"
                ]
            ),
            int(
                row[
                    "sentence_id"
                ]
            ),
            prompt_version,
        )

        if key in completed:
            skipped += 1
            continue

        # -----------------------------------------------------------
        # Build provider request.
        #
        # IMPORTANT:
        # build_request_text() reads only:
        #     query
        #     context_json
        #     sentence
        #
        # Gold labels/router metadata are not included.
        # -----------------------------------------------------------

        user_text, context_texts = (
            build_request_text(row)
        )

        # -----------------------------------------------------------
        # Provider call.
        # -----------------------------------------------------------

        result = call_qwen(
            system_instruction=system_instruction,
            user_text=user_text,
        )

        # -----------------------------------------------------------
        # Persist complete raw result.
        # -----------------------------------------------------------

        record = {
            "record_type": (
                "fajc_verifier_judgment"
            ),
            "status": "success",
            "timestamp_utc": now_utc(),
            "run_started_utc": started_utc,
            "judge_id": JUDGE_ID,
            "provider": PROVIDER,
            "model": MODEL,
            "prompt_version": prompt_version,
            "schema_version": SCHEMA_VERSION,
            "verifier": verifier,
            "seed": SEED,
            "temperature": TEMPERATURE,
            "think": THINK,
            "language": str(
                row["language"]
            ),
            "query_id": str(
                row["query_id"]
            ),
            "sentence_id": int(
                row["sentence_id"]
            ),
            "outer_evaluation_fold": int(
                row[
                    "outer_evaluation_fold"
                ]
            ),
            "verdict": result[
                "parsed"
            ][
                "verdict"
            ],
            "rationale": result[
                "parsed"
            ][
                "rationale"
            ],
            "request_latency_seconds": result[
                "latency_seconds"
            ],
            "attempts_used": result[
                "attempts_used"
            ],
            "retry_errors": result[
                "retry_errors"
            ],
            "usage": result[
                "raw_response"
            ].get(
                "usage"
            ),
            "tools_enabled": False,
            "web_search_enabled": False,
            "external_retrieval_enabled": False,
            "gold_labels_loaded_by_runner": True,
            "gold_labels_sent_to_provider": False,
            "input": {
                "question": str(
                    row["query"]
                ),
                "context_texts": context_texts,
                "candidate_sentence": str(
                    row["sentence"]
                ),
                "exact_prompt": user_text,
                "full_request_text_sha256": (
                    sha256_text(
                        user_text
                    )
                ),
                "context_text_sha256": (
                    sha256_text(
                        json.dumps(
                            context_texts,
                            ensure_ascii=False,
                            separators=(
                                ",",
                                ":",
                            ),
                        )
                    )
                ),
            },
            "raw_response": result[
                "raw_response"
            ],
            "request_body_sha256": result[
                "request_body_sha256"
            ],
        }

        append_fsync(
            jsonl_path,
            record,
        )

        completed.add(
            key
        )

        attempted += 1

        print(
            f"[{attempted}/{len(rows)}] "
            f"{verifier.upper()} "
            f"fold={key[0]} "
            f"{key[1]} "
            f"q={key[2]} "
            f"s={key[3]} "
            f"-> {record['verdict']} "
            f"({record['request_latency_seconds']:.2f}s)",
            flush=True,
        )

    # ---------------------------------------------------------------
    # Write manifest.
    # ---------------------------------------------------------------

    manifest = {
        "experiment_id": (
            "EXP2_FAJC_VERIFIER_DEVELOPMENT"
        ),
        "status": "PASS",
        "timestamp_utc": now_utc(),
        "judge_id": JUDGE_ID,
        "provider": PROVIDER,
        "model": MODEL,
        "verifier": verifier,
        "prompt_version": prompt_version,
        "schema_version": SCHEMA_VERSION,
        "development_artifact_path": str(
            DEVELOPMENT_PATH
        ),
        "development_artifact_sha256": (
            EXPECTED_DEVELOPMENT_SHA256
        ),
        "development_artifact_rows": (
            EXPECTED_DEVELOPMENT_ROWS
        ),
        "used_partition": "development",
        "used_outer_folds": sorted(
            EXPECTED_DEVELOPMENT_FOLDS
        ),
        "smoke_mode": smoke,
        "requested_rows": int(
            len(rows)
        ),
        "attempted_this_run": attempted,
        "skipped_existing_successes": skipped,
        "output_jsonl": str(
            jsonl_path
        ),
        "seed": SEED,
        "temperature": TEMPERATURE,
        "think": THINK,
        "tools_enabled": False,
        "web_search_enabled": False,
        "external_retrieval_enabled": False,
        "gold_labels_loaded_by_runner": True,
        "gold_labels_sent_to_provider": False,
        "calibration_rows_sent_to_provider": False,
        "outer_test_rows_sent_to_provider": False,
        "outer_test_labels_used": False,
        "raw_artifacts_modified": False,
        "router_artifacts_modified": False,
        "note": (
            "Development-stage candidate verifier run. "
            "Prompt is not frozen by this artifact and must "
            "not be selected using outer-test results."
        ),
    }

    manifest_path.write_text(
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        f"\nPASS — {verifier.upper()} "
        f"{'smoke' if smoke else 'development'} "
        f"run complete.",
        flush=True,
    )

    print(
        f"Output:   {jsonl_path}",
        flush=True,
    )

    print(
        f"Manifest: {manifest_path}",
        flush=True,
    )


# ============================================================================
# Main
# ============================================================================

def main() -> None:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--verifier",
        choices=[
            "ani",
            "con",
            "both",
        ],
        default="both",
    )

    parser.add_argument(
        "--smoke",
        action="store_true",
        help=(
            "Run 5 ANI + 5 CON total, "
            "one example per outer fold."
        ),
    )

    args = parser.parse_args()

    print(
        "=" * 72
    )

    print(
        "FAJC-RAG VERIFIER DEVELOPMENT — QWEN3-8B"
    )

    print(
        "=" * 72
    )

    print(
        f"Development artifact: "
        f"{DEVELOPMENT_PATH}"
    )

    print(
        f"Expected SHA-256:     "
        f"{EXPECTED_DEVELOPMENT_SHA256}"
    )

    print(
        f"Mode:                 "
        f"{'SMOKE' if args.smoke else 'FULL DEVELOPMENT'}"
    )

    print(
        f"Verifier:             "
        f"{args.verifier}"
    )

    print(
        "Outer-test access:    DISABLED"
    )

    print(
        "Calibration calls:    DISABLED"
    )

    print(
        "Gold labels sent:     NO"
    )

    print(
        "Tools/web/retrieval:  DISABLED"
    )

    print(
        "=" * 72
    )

    # ---------------------------------------------------------------
    # Validate exact approved development artifact.
    # ---------------------------------------------------------------

    development = (
        validate_development_artifact()
    )

    print(
        f"Development rows available: "
        f"{len(development)}",
        flush=True,
    )

    # ---------------------------------------------------------------
    # Optional additional parser sanity check.
    #
    # This checks the first development row before making any model
    # calls. It catches context serialization issues early.
    # ---------------------------------------------------------------

    first_row = development.iloc[0]

    parsed_context = parse_context(
        first_row["context_json"]
    )

    print(
        f"Context parser check: PASS "
        f"({len(parsed_context)} passages in first development row)",
        flush=True,
    )

    # ---------------------------------------------------------------
    # Determine requested verifier(s).
    # ---------------------------------------------------------------

    if args.verifier == "both":
        verifiers = [
            "ani",
            "con",
        ]
    else:
        verifiers = [
            args.verifier
        ]

    # ---------------------------------------------------------------
    # Execute requested development verifier(s).
    # ---------------------------------------------------------------

    for verifier in verifiers:

        run_verifier(
            development,
            verifier,
            smoke=args.smoke,
        )


# ============================================================================
# Entry point
# ============================================================================

if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:

        print(
            "\nInterrupted.",
            file=sys.stderr,
        )

        raise SystemExit(130)

    except Exception as exc:

        print(
            f"\nFAIL: {exc}",
            file=sys.stderr,
        )

        raise SystemExit(1)