"""Use-case scoring via LLM with weighted overall priority."""

from __future__ import annotations

from models import (
    ALL_QUESTIONS,
    WEIGHTS,
    CategoryScore,
    ExtractedAnswers,
    UseCaseScore,
)
from prompts import COMPLETENESS_NOTE, SCORING_SYSTEM, scoring_user_prompt
from llm import complete_json


def _answers_for_prompt(answers: ExtractedAnswers) -> dict[str, str]:
    return {
        key: (getattr(answers, key) or "Not provided")
        for key in ALL_QUESTIONS
    }


def score_use_case(
    answers: ExtractedAnswers,
    free_text: str | None = None,
) -> UseCaseScore:
    """Score Value / Feasibility / Risk / Readiness and compute overall priority."""
    result = complete_json(
        system=SCORING_SYSTEM,
        user=scoring_user_prompt(_answers_for_prompt(answers), free_text=free_text),
        schema=UseCaseScore,
    )

    # Recompute weighted priority locally so UI math is always consistent
    overall = (
        result.value.score * WEIGHTS["value"]
        + result.feasibility.score * WEIGHTS["feasibility"]
        + result.risk.score * WEIGHTS["risk"]
        + result.readiness.score * WEIGHTS["readiness"]
    )
    return result.model_copy(
        update={
            "overall_priority": round(overall, 2),
            "completeness_note": COMPLETENESS_NOTE,
        }
    )


def heuristic_score(answers: ExtractedAnswers) -> UseCaseScore:
    """Deterministic offline scorer for smoke tests (no API key required).

    Completeness-biased: more answered questions → higher scores, with mild
    keyword nudges. Not a substitute for the LLM scorer in production.
    """

    def category_score(keys: list[str], label: str) -> CategoryScore:
        filled = [k for k in keys if getattr(answers, k) not in (None, "")]
        filled_set = set(filled)
        ratio = len(filled) / len(keys) if keys else 0.0
        base = 1 + round(ratio * 4)  # 1..5
        citations = [
            f"{ALL_QUESTIONS[k]}: {getattr(answers, k)}"
            for k in filled
        ]
        for k in keys:
            if k not in filled_set:
                citations.append(f"{ALL_QUESTIONS[k]}: not provided")
        if not citations:
            citations = ["not provided"]
        reasoning = (
            f"{label}: {len(filled)}/{len(keys)} fields provided. "
            "Heuristic score for offline testing only."
        )
        return CategoryScore(
            score=int(max(1, min(5, base))),
            reasoning=reasoning,
            cited_support=citations[:6],
        )

    value = category_score(
        [
            "process_or_task",
            "time_hours_per_person_per_week",
            "people_count",
            "frequency",
            "outcome_for_roles",
            "cost_or_revenue_impact",
        ],
        "Value",
    )
    feasibility = category_score(
        [
            "data_or_systems",
            "data_available_and_clean",
            "process_clarity",
            "integrations_required",
            "technical_blockers",
        ],
        "Feasibility",
    )
    risk = category_score(
        [
            "sensitive_or_regulated_data",
            "mistake_impact",
            "compliance_legal_audit",
            "change_and_resistance",
        ],
        "Risk",
    )
    readiness = category_score(
        [
            "owner_or_sponsor",
            "leadership_support",
            "skills_and_tools",
            "timeline_or_urgency",
        ],
        "Readiness",
    )

    overall = (
        value.score * WEIGHTS["value"]
        + feasibility.score * WEIGHTS["feasibility"]
        + risk.score * WEIGHTS["risk"]
        + readiness.score * WEIGHTS["readiness"]
    )
    if overall >= 4.0:
        rec = "Proceed"
    elif overall >= 2.5:
        rec = "Needs more discovery"
    else:
        rec = "High risk – pause"

    return UseCaseScore(
        value=value,
        feasibility=feasibility,
        risk=risk,
        readiness=readiness,
        overall_priority=round(overall, 2),
        recommendation=rec,
        completeness_note=COMPLETENESS_NOTE,
    )
