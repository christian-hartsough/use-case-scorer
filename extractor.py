"""LLM extraction and follow-up question generation."""

from __future__ import annotations

import re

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


def offline_extract(user_text: str) -> ExtractedAnswers:
    """Best-effort keyword/regex extraction for offline mode (no API)."""
    text = (user_text or "").strip()
    data: dict[str, str | None] = {key: None for key in ALL_QUESTIONS}
    if not text:
        return ExtractedAnswers()

    data["process_or_task"] = text[:500]

    hours = re.search(
        r"(?:~|about\s+|approx(?:imately)?\s+)?(\d+(?:\.\d+)?)\s*hours?"
        r"\s+per\s+(?:person|analyst|user|employee|agent|fte)",
        text,
        re.I,
    )
    if hours:
        data["time_hours_per_person_per_week"] = hours.group(1)

    people = re.search(
        r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
        r"\s+(?:AP\s+)?(?:analysts|people|users|employees|agents|staff|associates)\b",
        text,
        re.I,
    )
    if people:
        raw = people.group(1)
        word_numbers = {
            "one": "1",
            "two": "2",
            "three": "3",
            "four": "4",
            "five": "5",
            "six": "6",
            "seven": "7",
            "eight": "8",
            "nine": "9",
            "ten": "10",
            "eleven": "11",
            "twelve": "12",
        }
        data["people_count"] = word_numbers.get(raw.lower(), raw)

    for word in (
        "daily",
        "weekly",
        "monthly",
        "hourly",
        "per customer",
        "per transaction",
    ):
        if re.search(rf"\b{re.escape(word)}\b", text, re.I):
            data["frequency"] = word
            break

    systems: list[str] = []
    for name in (
        "SharePoint",
        "Dataverse",
        "Power BI",
        "Power Automate",
        "Salesforce",
        "ServiceNow",
        "Excel",
        "email",
        "SAP",
        "API",
    ):
        if re.search(rf"\b{re.escape(name)}\b", text, re.I):
            systems.append(name)
    if systems:
        joined = ", ".join(dict.fromkeys(systems))
        data["data_or_systems"] = joined
        data["integrations_required"] = joined

    outcomes: list[str] = []
    if re.search(r"fewer errors|less errors|error reduction", text, re.I):
        outcomes.append("fewer errors")
    faster = re.search(r"faster\s+\w+", text, re.I)
    if faster:
        outcomes.append(faster.group(0).lower())
    if re.search(r"time back|save time|time saved", text, re.I):
        outcomes.append("time back")
    if outcomes:
        data["outcome_for_roles"] = ", ".join(dict.fromkeys(outcomes))

    if re.search(
        r"leadership is supportive|executive support|leadership support",
        text,
        re.I,
    ):
        data["leadership_support"] = "yes — leadership supportive"

    owner = re.search(
        r"(?:owner|sponsor)\s+(?:is|:\s*)\s*(.+?)(?:\.|$)",
        text,
        re.I,
    )
    if owner:
        data["owner_or_sponsor"] = owner.group(1).strip()

    timeline = re.search(
        r"(?:timeline|urgency|deadline)\s+(?:is|:\s*)\s*(.+?)(?:\.|$)",
        text,
        re.I,
    )
    if timeline:
        data["timeline_or_urgency"] = timeline.group(1).strip()
    elif re.search(r"\bthis quarter\b|\bby\s+Q[1-4]\b|\burgent\b", text, re.I):
        hit = re.search(r"this quarter|by\s+Q[1-4]|urgent", text, re.I)
        if hit:
            data["timeline_or_urgency"] = hit.group(0)

    blockers = re.search(
        r"(?:no known technical blockers|no technical blockers|technical blockers?\s*:\s*(.+?))(?:\.|$)",
        text,
        re.I,
    )
    if blockers:
        data["technical_blockers"] = (
            blockers.group(1).strip()
            if blockers.lastindex
            else "none known"
        )

    return ExtractedAnswers.model_validate(data)


def offline_merge_reply(
    existing: ExtractedAnswers,
    user_reply: str,
) -> ExtractedAnswers:
    """Merge a free-text follow-up reply without calling an LLM."""
    reply = (user_reply or "").strip()
    if not reply:
        return existing

    patch = offline_extract(reply)
    # Avoid replacing a richer process summary with the short follow-up blob.
    if existing.process_or_task and patch.process_or_task == reply[:500]:
        patch = patch.model_copy(update={"process_or_task": None})

    merged = existing.merge(patch)
    # If nothing structured was found, stash the reply into the first gap.
    if merged.model_dump() == existing.model_dump():
        data = existing.model_dump()
        for key in existing.missing_keys():
            data[key] = reply
            break
        merged = ExtractedAnswers.model_validate(data)
    return merged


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
