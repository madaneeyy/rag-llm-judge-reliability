"""
Experiment 1.1a — Gemini structured-output compatibility test.

Purpose:
    Make ONE Gemini 3.8 Flash generation call using the locked factuality
    prompt and a minimal Gemini-compatible JSON schema.

This is an infrastructure test only. It is deliberately limited to one call
to avoid consuming unnecessary free-tier quota while debugging SDK/schema
compatibility.

No gold labels are sent to the model.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, NoReturn

import pandas as pd
from dotenv import load_dotenv

PROJECT_ROOT = Path(r"D:\rag-llm-judge-reliability")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.prompts.baseline_judge import (
    FactualityJudgment,
    SYSTEM_INSTRUCTION,
    format_user_input,
)

CANONICAL_PATH = PROJECT_ROOT / "data" / "processed" / "memerag_ext_canonical.parquet"
MODEL = "gemini-3.8-flash"


# IMPORTANT:
# Do not pass Pydantic's generated JSON Schema directly to the legacy
# generate_content response_schema path in this environment. It serializes
# `additionalProperties`, which the server is rejecting.
#
# This minimal schema contains only fields needed by the Gemini endpoint.
GEMINI_RESPONSE_SCHEMA: dict[str, object] = {
    "type": "OBJECT",
    "properties": {
        "verdict": {
            "type": "STRING",
            "enum": ["Supported", "Not Supported"],
        },
        "rationale": {
            "type": "STRING",
        },
    },
    "required": ["verdict", "rationale"],
}



def fail(message: str) -> NoReturn:
    raise RuntimeError(message)


def main() -> int:
    try:
        load_dotenv(PROJECT_ROOT / ".env")

        if not os.environ.get("GEMINI_API_KEY"):
            fail("GEMINI_API_KEY is not configured")

        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise RuntimeError(
                "Install the Google GenAI SDK with: pip install google-genai"
            ) from exc

        df = pd.read_parquet(CANONICAL_PATH, engine="pyarrow")
        subset = df[
            df["language"].astype(str).str.upper() == "DE"
        ].sort_values(
            ["query_id", "sentence_id"],
            kind="mergesort",
        )

        if subset.empty:
            fail("No German smoke-test row found")

        row = subset.iloc[0]

        context = json.loads(str(row["context_json"]))
        if not isinstance(context, list) or not context:
            fail("Invalid context list")

        context_texts = []
        for entry in context:
            if not isinstance(entry, dict) or set(entry.keys()) != {"text"}:
                fail("Unexpected context structure")
            if not isinstance(entry["text"], str) or not entry["text"].strip():
                fail("Invalid context text")
            context_texts.append(entry["text"])

        user_text = format_user_input(
            question=str(row["query"]),
            context_texts=context_texts,
            candidate_sentence=str(row["sentence"]),
        )

        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

        response = client.models.generate_content(
            model=MODEL,
            contents=SYSTEM_INSTRUCTION + "\n\n" + user_text,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=GEMINI_RESPONSE_SCHEMA,
                max_output_tokens=1024,
                thinking_config=types.ThinkingConfig(
                    thinking_level="medium"
                ),
            ),
        )

        content = getattr(response, "text", None)
        if not isinstance(content, str) or not content.strip():
            fail("Gemini returned empty response text")

        parsed = json.loads(content)
        validated = FactualityJudgment.model_validate(parsed)

        print("=" * 70)
        print("GEMINI STRUCTURED-OUTPUT COMPATIBILITY TEST")
        print("=" * 70)
        print(f"Model: {MODEL}")
        print(f"Example: {row['language']} q={row['query_id']} s={row['sentence_id']}")
        print("Gold labels sent to model: NO")
        print("Schema mode: minimal Gemini JSON schema")
        print(f"Verdict: {validated.verdict}")
        print(f"Rationale: {validated.rationale}")
        print()
        print(
            "Usage metadata:",
            getattr(response, "usage_metadata", None),
        )
        print()
        print("RESULT: PASS")
        print("=" * 70)

        return 0

    except Exception as exc:
        print("=" * 70)
        print("GEMINI STRUCTURED-OUTPUT COMPATIBILITY TEST FAILED")
        print("=" * 70)
        print(f"{type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
