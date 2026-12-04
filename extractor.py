"""LLM extraction and follow-up question generation."""

from __future__ import annotations

from models import (
    ALL_QUESTIONS,
    ExtractedAnswers,
    FollowUpBatch,
    FollowUpQuestion,
)
from prompts import (
    EXTRACTION_SYSTEM,
    FOLLOWUP_SYSTEM,
    MERGE_ANSWERS_SYSTEM,
    extraction_user_prompt,
    followup_user_prompt,
    merge_answers_user_prompt,
)
from llm import complete_json


def extract_answers(user_text: str) -> ExtractedAnswers:
    """Extract structured answers from a free-text use-case description."""
    return complete_json(
        system=EXTRACTION_SYSTEM,
        user=extraction_user_prompt(user_text),
        schema=ExtractedAnswers,
    )


def generate_followups(answers: ExtractedAnswers) -> FollowUpBatch:
    """Ask only about unanswered questions."""
    missing = answers.missing_keys()
    if not missing:
        return FollowUpBatch(questions=[])

    known = {
        k: getattr(answers, k)
        for k in answers.answered_keys()
    }
    batch = complete_json(
        system=FOLLOWUP_SYSTEM,
        user=followup_user_prompt(known, missing),
        schema=FollowUpBatch,
    )

    # Guardrail: keep only truly missing keys, restore canonical wording if blank
    cleaned: list[FollowUpQuestion] = []
    seen: set[str] = set()
    for item in batch.questions:
        key = item.key
        if key not in missing or key in seen:
            continue
        question = item.question.strip() or ALL_QUESTIONS.get(key, key)
        cleaned.append(FollowUpQuestion(key=key, question=question))
        seen.add(key)

    # If the model skipped some missing keys, append them with canonical text
    for key in missing:
        if key not in seen:
            cleaned.append(FollowUpQuestion(key=key, question=ALL_QUESTIONS[key]))

    return FollowUpBatch(questions=cleaned)


def merge_user_reply(
    existing: ExtractedAnswers,
    user_reply: str,
    target_keys: list[str] | None = None,
) -> ExtractedAnswers:
    """Merge new free-text answers into the existing extraction."""
    patch = complete_json(
        system=MERGE_ANSWERS_SYSTEM,
        user=merge_answers_user_prompt(
            existing.model_dump(),
            user_reply,
            target_keys=target_keys,
        ),
        schema=ExtractedAnswers,
    )
    return existing.merge(patch)


def apply_manual_edits(
    existing: ExtractedAnswers,
    edits: dict[str, str],
) -> ExtractedAnswers:
    """Apply UI corrections (empty string clears a field)."""
    data = existing.model_dump()
    for key, value in edits.items():
        if key not in ALL_QUESTIONS:
            continue
        stripped = value.strip() if isinstance(value, str) else value
        data[key] = stripped if stripped else None
    return ExtractedAnswers.model_validate(data)
