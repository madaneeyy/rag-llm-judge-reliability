"""
Experiment 1.1c — Gemini 3.5 Flash-Lite compatibility probe.

Exactly ONE generation call.

This probe uses the current Gemini Interactions API and the current
Gemini 3.5 Flash-Lite model. It does not alter the locked primary matrix until
the call succeeds.

No gold labels are sent to the model.
No tools or web search are enabled.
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

CANONICAL_PATH = (
    PROJECT_ROOT / "data" / "processed" / "memerag_ext_canonical.parquet"
)

MODEL = "gemini-3.5-flash-lite"

GEMINI_RESPONSE_FORMAT = {
    "type": "text",
    "mime_type": "application/json",
    "schema": {
        "type": "object",
        "properties": {
            "verdict": {
                "type": "string",
                "enum": ["Supported", "Not Supported"],
            },
            "rationale": {
                "type": "string",
            },
        },
        "required": ["verdict", "rationale"],
    },
}


def fail(message: str) -> NoReturn:
    raise RuntimeError(message)


def get_model_text(interaction: Any) -> str:
    text = getattr(interaction, "output_text", None)

    if isinstance(text, str) and text.strip():
        return text.strip()

    fail(
        "Gemini Interaction returned no non-empty output_text. "
        f"Response type={type(interaction).__name__}"
    )


def main() -> int:
    try:
        load_dotenv(PROJECT_ROOT / ".env")

        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key or not api_key.strip():
            fail("GEMINI_API_KEY is not configured")

        try:
            from google import genai
        except ImportError as exc:
            raise RuntimeError(
                "Google GenAI SDK is missing. Install with: pip install google-genai"
            ) from exc

        df = pd.read_parquet(CANONICAL_PATH, engine="pyarrow")

        subset = df[
            df["language"].astype(str).str.upper() == "DE"
        ].sort_values(
            ["query_id", "sentence_id"],
            kind="mergesort",
        )

        if subset.empty:
            fail("No German canonical example found")

        row = subset.iloc[0]

        context = json.loads(str(row["context_json"]))
        if not isinstance(context, list) or not context:
            fail("Invalid context list")

        context_texts: list[str] = []

        for index, entry in enumerate(context):
            if not isinstance(entry, dict) or set(entry.keys()) != {"text"}:
                fail(
                    f"Unexpected context entry schema at index {index}"
                )

            text = entry["text"]
            if not isinstance(text, str) or not text.strip():
                fail(
                    f"Invalid context text at index {index}"
                )

            context_texts.append(text)

        user_text = format_user_input(
            question=str(row["query"]),
            context_texts=context_texts,
            candidate_sentence=str(row["sentence"]),
        )

        client = genai.Client(api_key=api_key)

        interaction = client.interactions.create(
            model=MODEL,
            input=SYSTEM_INSTRUCTION + "\n\n" + user_text,
            response_format=GEMINI_RESPONSE_FORMAT,
            generation_config={
                "thinking_level": "medium",
            },
            store=False,
        )

        content = get_model_text(interaction)

        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as exc:
            fail(f"Gemini returned non-JSON output: {exc}")

        try:
            validated = FactualityJudgment.model_validate(parsed)
        except Exception as exc:
            fail(
                "Gemini JSON failed local schema validation: "
                f"{type(exc).__name__}: {exc}"
            )

        print("=" * 70)
        print("GEMINI 3.5 FLASH-LITE INTERACTIONS API PROBE")
        print("=" * 70)
        print(f"Model: {MODEL}")
        print(
            f"Example: {row['language']} "
            f"q={row['query_id']} s={row['sentence_id']}"
        )
        print("Gold labels sent to model: NO")
        print("Tools/web/retrieval: DISABLED")
        print("Response format: JSON Schema")
        print(f"Verdict: {validated.verdict}")
        print(f"Rationale: {validated.rationale}")
        print()
        print(
            "Usage metadata:",
            getattr(interaction, "usage", None),
        )
        print()
        print(
            "RESULT: PASS — Gemini 3.5 Flash-Lite is technically compatible "
            "with the baseline judge contract."
        )
        print(
            "This does NOT by itself freeze the model matrix; it only validates "
            "API/model/schema compatibility."
        )
        print("=" * 70)

        return 0

    except Exception as exc:
        print("=" * 70)
        print("GEMINI 3.5 FLASH-LITE INTERACTIONS API PROBE FAILED")
        print("=" * 70)
        print(f"{type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
