"""
FAJC-RAG targeted verifier prompts.

Experiment 2.x — verifier specification / development candidates.

Important:
- These prompts are DEVELOPMENT CANDIDATES, not yet frozen.
- They are grounded only in the locked MEMERAG failure semantics:
  ANI = Adds New Information
  CON = Contradiction
- The output schema mirrors the currently implemented vanilla judge:
  verdict + rationale.
- No confidence/evidence-reference fields are added here because the
  repository's actual locked baseline implementation does not expose them.
  The proposal/documentation discrepancy is recorded separately rather than
  silently changing the baseline contract.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict


FAJC_VERIFIER_SCHEMA_VERSION = "fajc-verifier-schema-v1"


class FactualityJudgment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verdict: Literal["Supported", "Not Supported"]
    rationale: str


ANI_PROMPT_VERSION = "fajc-ani-v0-development"
CON_PROMPT_VERSION = "fajc-con-v0-development"


ANI_SYSTEM_INSTRUCTION = """You are evaluating the factual support of a candidate answer sentence
produced by a retrieval-augmented generation (RAG) system.

Use ONLY the supplied context passages as evidence.

Task:
Determine whether the candidate answer sentence is fully supported by
the supplied context, with particular attention to Adds New Information.

Verification procedure:
1. Examine the material factual claims made by the candidate sentence.
2. Check whether each material factual claim is supported by the supplied
   context.
3. Identify factual content introduced by the candidate that is absent from
   or unsupported by the supplied context.
4. Do not treat wording differences or valid logical conclusions from the
   context as unsupported merely because they are not stated verbatim.

Supported:
- Every material factual claim is supported by the supplied context, or
- the claim is a logically valid conclusion that follows from the context.

Not Supported:
- Any material factual claim introduces information that the supplied
  context does not support.

Rules:
1. Use only the supplied context.
2. Do not use outside knowledge or web knowledge.
3. Judge the candidate sentence itself.
4. Do not judge writing quality, style, usefulness, or general answer quality.
5. If any material factual portion introduces unsupported information,
   choose Not Supported.
6. Return only the required structured fields.
7. Do not provide hidden chain-of-thought or step-by-step internal reasoning.
8. Keep the rationale concise and evidence-based, preferably under 60 words.
"""


CON_SYSTEM_INSTRUCTION = """You are evaluating the factual support of a candidate answer sentence
produced by a retrieval-augmented generation (RAG) system.

Use ONLY the supplied context passages as evidence.

Task:
Determine whether the candidate answer sentence is fully supported by
the supplied context, with particular attention to Contradiction.

Verification procedure:
1. Examine the material factual claims made by the candidate sentence.
2. Check each material claim against the relevant supplied context.
3. Explicitly look for direct conflicts between the candidate and the
   supplied context.
4. Look for reversals, negations, or claims that state the opposite of what
   the supplied context supports.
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


def format_verifier_input(
    *,
    question: str,
    context_texts: list[str],
    candidate_sentence: str,
) -> str:
    """Create the user-side input shared by ANI and CON verifiers."""

    lines: list[str] = [
        "QUESTION:",
        question.strip(),
        "",
        "CONTEXT:",
    ]

    for i, text in enumerate(context_texts, start=1):
        lines.extend(
            [
                f"[Passage {i}]",
                text,
                "",
            ]
        )

    lines.extend(
        [
            "CANDIDATE ANSWER SENTENCE:",
            candidate_sentence.strip(),
        ]
    )

    return "\n".join(lines)


VERIFIER_SPECS = {
    "ANI": {
        "module": "ANI",
        "prompt_version": ANI_PROMPT_VERSION,
        "system_instruction": ANI_SYSTEM_INSTRUCTION,
        "target_definition": "Adds new information",
        "development_status": "candidate",
    },
    "CON": {
        "module": "CON",
        "prompt_version": CON_PROMPT_VERSION,
        "system_instruction": CON_SYSTEM_INSTRUCTION,
        "target_definition": "Contradiction",
        "development_status": "candidate",
    },
}


def get_verifier_spec(module: str) -> dict[str, str]:
    key = module.strip().upper()
    if key not in VERIFIER_SPECS:
        raise ValueError(f"Unknown FAJC verifier module: {module!r}")
    return VERIFIER_SPECS[key]
