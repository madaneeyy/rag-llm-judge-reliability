"""
Experiment 1.0a — Free-provider preflight (NO generation).

Purpose:
    Verify that the user's locally configured Groq and/or Gemini API keys
    authenticate and that the exact locked model IDs are visible to the account.

IMPORTANT:
    This script does NOT call a text-generation endpoint. It only lists models.
    Therefore it does not create benchmark judgments, and it does not spend
    generation quota. Provider-side request accounting may still count ordinary
    API requests, so do not run it repeatedly.

Required local environment variables:
    GROQ_API_KEY
    GEMINI_API_KEY

Windows PowerShell example:
    $env:GROQ_API_KEY="..."
    $env:GEMINI_API_KEY="..."

or put them in .env and use python-dotenv.

Run from:
    D:\rag-llm-judge-reliability

Command:
    python scripts\09_free_provider_preflight.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv


PROJECT_ROOT = Path(r"D:\rag-llm-judge-reliability")

GROQ_MODEL = "openai/gpt-oss-120b"
GEMINI_MODEL = "gemini-3.8-flash"

# Never print key values, even partially.
load_dotenv(PROJECT_ROOT / ".env")


def fail(message: str) -> "NoReturn":
    raise RuntimeError(message)


def check_project_root() -> None:
    if not PROJECT_ROOT.exists():
        fail(f"Project root does not exist: {PROJECT_ROOT}")

    if Path.cwd().resolve() != PROJECT_ROOT.resolve():
        fail(
            "Run from the project root:\n"
            f"Expected: {PROJECT_ROOT}\n"
            f"Observed: {Path.cwd().resolve()}"
        )


def env_present(name: str) -> bool:
    value = os.environ.get(name)
    return bool(value and value.strip())


def probe_groq() -> dict[str, Any]:
    key = os.environ.get("GROQ_API_KEY")
    if not key or not key.strip():
        return {
            "configured": False,
            "authenticated": False,
            "target_model_visible": False,
            "message": "GROQ_API_KEY is not configured.",
        }

    try:
        from groq import Groq
    except ImportError:
        return {
            "configured": True,
            "authenticated": False,
            "target_model_visible": False,
            "message": (
                "Groq SDK is not installed. Run: pip install groq"
            ),
        }

    try:
        client = Groq(api_key=key)
        models = client.models.list()

        model_ids = {
            str(item.id)
            for item in models.data
            if getattr(item, "id", None) is not None
        }

        return {
            "configured": True,
            "authenticated": True,
            "target_model_visible": GROQ_MODEL in model_ids,
            "message": (
                f"{GROQ_MODEL} visible"
                if GROQ_MODEL in model_ids
                else f"{GROQ_MODEL} not present in models.list()"
            ),
        }

    except Exception as exc:
        return {
            "configured": True,
            "authenticated": False,
            "target_model_visible": False,
            "message": f"Groq API preflight failed: {type(exc).__name__}: {exc}",
        }


def probe_gemini() -> dict[str, Any]:
    key = os.environ.get("GEMINI_API_KEY")
    if not key or not key.strip():
        return {
            "configured": False,
            "authenticated": False,
            "target_model_visible": False,
            "message": "GEMINI_API_KEY is not configured.",
        }

    try:
        from google import genai
    except ImportError:
        return {
            "configured": True,
            "authenticated": False,
            "target_model_visible": False,
            "message": (
                "Google GenAI SDK is not installed. "
                "Run: pip install google-genai"
            ),
        }

    try:
        client = genai.Client(api_key=key)

        # Google returns a pager-like iterable. We only inspect model metadata.
        model_ids: set[str] = set()
        for model in client.models.list():
            model_name = getattr(model, "name", None)
            if isinstance(model_name, str):
                # Google model metadata commonly uses "models/<id>".
                model_ids.add(
                    model_name.removeprefix("models/")
                )

        return {
            "configured": True,
            "authenticated": True,
            "target_model_visible": GEMINI_MODEL in model_ids,
            "message": (
                f"{GEMINI_MODEL} visible"
                if GEMINI_MODEL in model_ids
                else f"{GEMINI_MODEL} not present in models.list()"
            ),
        }

    except Exception as exc:
        return {
            "configured": True,
            "authenticated": False,
            "target_model_visible": False,
            "message": (
                f"Gemini API preflight failed: "
                f"{type(exc).__name__}: {exc}"
            ),
        }


def main() -> int:
    try:
        check_project_root()

        print("=" * 70)
        print("ZERO-COST PROVIDER PREFLIGHT — NO GENERATION")
        print("=" * 70)
        print()
        print(f"Groq target   : {GROQ_MODEL}")
        print(f"Gemini target : {GEMINI_MODEL}")
        print()

        groq = probe_groq()
        gemini = probe_gemini()

        print("Groq:")
        print(f"  Key configured       : {'YES' if groq['configured'] else 'NO'}")
        print(
            f"  Authentication      : "
            f"{'PASS' if groq['authenticated'] else 'NOT VERIFIED'}"
        )
        print(
            f"  Target model visible: "
            f"{'YES' if groq['target_model_visible'] else 'NO'}"
        )
        print(f"  Status               : {groq['message']}")
        print()

        print("Gemini:")
        print(f"  Key configured       : {'YES' if gemini['configured'] else 'NO'}")
        print(
            f"  Authentication      : "
            f"{'PASS' if gemini['authenticated'] else 'NOT VERIFIED'}"
        )
        print(
            f"  Target model visible: "
            f"{'YES' if gemini['target_model_visible'] else 'NO'}"
        )
        print(f"  Status               : {gemini['message']}")
        print()

        active = [
            name
            for name, result in [
                ("Groq", groq),
                ("Gemini", gemini),
            ]
            if result["authenticated"] and result["target_model_visible"]
        ]

        print("=" * 70)
        if active:
            print("PREFLIGHT COMPLETE")
            print("=" * 70)
            print("Ready providers: " + ", ".join(active))
            print(
                "No generation endpoint was called. "
                "No benchmark result was created."
            )
            return 0

        print("PREFLIGHT INCOMPLETE")
        print("=" * 70)
        print(
            "No provider is currently verified. Configure an API key and "
            "install the corresponding SDK, then rerun."
        )
        return 0

    except Exception as exc:
        print()
        print("=" * 70)
        print("PREFLIGHT FAILED")
        print("=" * 70)
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
