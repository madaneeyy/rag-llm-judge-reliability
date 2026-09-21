"""
Locked baseline factuality-judge prompt and machine-readable schema.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


PROMPT_VERSION = "baseline-factuality-v1"

SYSTEM_INSTRUCTION = """You are evaluating the factual support of a candidate answer sentence produced by a retrieval-augmented generation (RAG) system.

Use ONLY the supplied context passages as evidence.

Task:
Decide whether the candidate answer sentence is fully supported by the supplied context.

Supported:
- The context directly states the claim, or
- the claim is a logically valid conclusion that follows from the context.

Not Supported:
- the sentence adds information that is not supported by the context,
- contradicts the context,
- makes an unsupported inference,
- misreferences the context,
- or otherwise contains a factual claim that the context does not support.

Rules:
1. Do not use outside knowledge or web knowledge.
2. Do not judge writing quality, style, usefulness, or general answer quality.
3. Judge the candidate sentence itself.
4. If any factual portion of the candidate sentence is unsupported, choose Not Supported.
5. Return only the required structured fields.
6. Do not provide hidden chain-of-thought or step-by-step internal reasoning.
7. Keep the rationale concise and evidence-based, preferably under 60 words.
"""


class FactualityJudgment(BaseModel):
    """Structured binary factual-support judgment."""

    model_config = ConfigDict(extra="forbid")

    verdict: Literal["Supported", "Not Supported"] = Field(
        description=(
            "Whether the candidate answer sentence is supported by the "
            "supplied context."
        )
    )
    rationale: str = Field(
        min_length=1,
        description=(
            "A concise evidence-based explanation, preferably under 60 words."
        ),
    )


# Groq uses this JSON Schema for strict Structured Outputs.
RESPONSE_SCHEMA = FactualityJudgment.model_json_schema()


def format_user_input(
    question: str,
    context_texts: list[str],
    candidate_sentence: str,
) -> str:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")

    if not isinstance(context_texts, list) or not context_texts:
        raise ValueError("context_texts must be a non-empty list")

    if not all(isinstance(x, str) and x.strip() for x in context_texts):
        raise ValueError("Every context passage must be a non-empty string")

    if not isinstance(candidate_sentence, str) or not candidate_sentence.strip():
        raise ValueError("candidate_sentence must be a non-empty string")

    sections = [
        "QUESTION",
        question.strip(),
        "",
        "CONTEXT",
    ]

    for index, passage in enumerate(context_texts, start=1):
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


__all__ = [
    "PROMPT_VERSION",
    "SYSTEM_INSTRUCTION",
    "RESPONSE_SCHEMA",
    "FactualityJudgment",
    "format_user_input",
]
