"""System and user prompts for extraction, follow-ups, and scoring."""

from __future__ import annotations

from models import ALL_QUESTIONS, CATEGORY_QUESTIONS, WEIGHTS

COMPLETENESS_NOTE = (
    "The more complete the information you provide, the more accurate "
    "the score and the higher the chance the use case will succeed."
)


def _question_catalog() -> str:
    lines: list[str] = []
    for category, questions in CATEGORY_QUESTIONS.items():
        lines.append(f"### {category.title()}")
        for key, text in questions.items():
            lines.append(f"- `{key}`: {text}")
        lines.append("")
    return "\n".join(lines).strip()


EXTRACTION_SYSTEM = f"""You are an expert analyst helping evaluate AI and automation use cases.

Your job is to extract answers to a fixed set of discovery questions from the user's free-text description.

Rules:
- Only fill a field when the user's text clearly supports an answer.
- If information is missing, ambiguous, or only implied weakly, leave that field null.
- Do not invent facts, numbers, systems, owners, or risk details.
- Prefer concise factual phrases over long prose.
- Use the exact field keys listed below.

Questions (field key → question):
{_question_catalog()}
"""


def extraction_user_prompt(user_text: str) -> str:
    return (
        "Extract every answer you can find from the use-case description below. "
        "Leave fields null when not clearly stated.\n\n"
        f"--- USE CASE DESCRIPTION ---\n{user_text.strip()}\n--- END ---"
    )


FOLLOWUP_SYSTEM = f"""You generate follow-up questions for an AI/automation use-case intake.

Rules:
- Ask ONLY about the missing question keys provided to you.
- Do not ask about keys that already have answers.
- Keep questions clear, concrete, and one topic per question.
- You may lightly rephrase for conversational flow, but preserve the intent of the original question.
- Prefer asking the highest-impact gaps first if you must prioritize; otherwise cover all missing keys.
- Return structured output with one entry per missing key you choose to ask now.

Original question catalog:
{_question_catalog()}
"""


def followup_user_prompt(
    known_answers: dict[str, str],
    missing_keys: list[str],
) -> str:
    known_lines = (
        "\n".join(f"- {k}: {v}" for k, v in known_answers.items())
        if known_answers
        else "(none yet)"
    )
    missing_lines = "\n".join(
        f"- `{k}`: {ALL_QUESTIONS[k]}" for k in missing_keys if k in ALL_QUESTIONS
    )
    return (
        "Known answers so far:\n"
        f"{known_lines}\n\n"
        "Missing question keys (ask only about these):\n"
        f"{missing_lines}\n\n"
        "Produce follow-up questions for the missing keys only."
    )


MERGE_ANSWERS_SYSTEM = """You update a structured use-case questionnaire from the user's latest reply.

Rules:
- Only update fields that the user's message clearly answers.
- Do not wipe existing answers unless the user explicitly corrects them.
- Leave unrelated fields unchanged (null in your output means "no update for this field").
- Be conservative: if unsure, leave the field null.
"""


def merge_answers_user_prompt(
    existing: dict[str, str | None],
    user_reply: str,
    target_keys: list[str] | None = None,
) -> str:
    existing_lines = "\n".join(
        f"- {k}: {v if v not in (None, '') else '(empty)'}" for k, v in existing.items()
    )
    focus = ""
    if target_keys:
        focus = (
            "\nFocus especially on these keys if answered:\n"
            + "\n".join(f"- `{k}`: {ALL_QUESTIONS.get(k, k)}" for k in target_keys)
            + "\n"
        )
    return (
        "Current answers:\n"
        f"{existing_lines}\n"
        f"{focus}\n"
        "User reply to incorporate:\n"
        f"---\n{user_reply.strip()}\n---\n\n"
        "Return an ExtractedAnswers object with ONLY the fields that should be set or corrected. "
        "Leave all other fields null."
    )


SCORING_SYSTEM = f"""You score AI and automation use cases on four categories.

Categories and intent:
- Value: business impact (time saved, scale, frequency, outcomes, financial impact).
- Feasibility: data/systems readiness, process clarity, integrations, technical blockers.
- Risk: sensitive data, mistake impact, compliance/legal/audit, change resistance.
- Readiness: owner/sponsor, leadership support, skills/tools, timeline/urgency.

Scoring scale (integer 1–5):
1 = very weak / major gaps or red flags
2 = weak
3 = moderate / mixed
4 = strong
5 = very strong / well supported

Rules:
- Cite which parts of the provided answers support each score.
- When information is missing, include "not provided" in cited_support and reflect that uncertainty in a lower or more cautious score.
- For Risk, higher score means lower risk / better risk posture (safer to proceed).
- For Readiness, higher score means more ready (clear owner, support, skills, urgency handled).
- Provide a short recommendation such as "Proceed", "Needs more discovery", or "High risk – pause".
- Also provide overall_priority as the weighted average using these weights:
  Value {WEIGHTS['value']:.0%}, Feasibility {WEIGHTS['feasibility']:.0%},
  Risk {WEIGHTS['risk']:.0%}, Readiness {WEIGHTS['readiness']:.0%}.

Always keep this note in mind for the user:
"{COMPLETENESS_NOTE}"
"""


def scoring_user_prompt(answers: dict[str, str], free_text: str | None = None) -> str:
    answer_lines = "\n".join(
        f"- {ALL_QUESTIONS.get(k, k)} → {v if v not in (None, '') else 'Not provided'}"
        for k, v in answers.items()
    )
    free = ""
    if free_text and free_text.strip():
        free = f"\nOriginal free-text description:\n---\n{free_text.strip()}\n---\n"
    return (
        "Score this use case from the answers below. "
        "Cite support for each category score; use 'not provided' when relevant.\n"
        f"{free}\n"
        "Structured answers:\n"
        f"{answer_lines}\n\n"
        "Return a complete UseCaseScore."
    )
