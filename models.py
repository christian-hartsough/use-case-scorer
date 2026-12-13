"""Pydantic models for use-case extraction and scoring."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Question keys (stable identifiers used across extraction, UI, and scoring)
# ---------------------------------------------------------------------------

VALUE_QUESTIONS: dict[str, str] = {
    "process_or_task": "What process or task is this for?",
    "time_hours_per_person_per_week": "How much time does it currently take (hours per person per week)?",
    "people_count": "How many people perform it?",
    "frequency": "What is the current frequency (daily, weekly, per customer, per transaction, etc.)?",
    "outcome_for_roles": "What specific outcome do the affected roles or teams gain (time back, fewer errors, faster decisions, revenue, compliance)?",
    "cost_or_revenue_impact": "What is the estimated cost reduction or revenue impact if improved?",
}

FEASIBILITY_QUESTIONS: dict[str, str] = {
    "data_or_systems": "What data or systems are involved?",
    "data_available_and_clean": "Is the data already available and clean?",
    "process_clarity": "How clear and standardized is the current process?",
    "integrations_required": "What systems, data sources, or tools must be connected or used (e.g., SharePoint, Dataverse, external API, Power BI, email)?",
    "technical_blockers": "Are there known technical blockers?",
}

RISK_QUESTIONS: dict[str, str] = {
    "sensitive_or_regulated_data": "Does it involve sensitive or regulated data?",
    "mistake_impact": "What happens if the AI or automation makes a mistake?",
    "compliance_legal_audit": "Are there compliance, legal, or audit requirements?",
    "change_and_resistance": "How much will users have to change how they work, and how resistant or unprepared are they likely to be?",
}

READINESS_QUESTIONS: dict[str, str] = {
    "owner_or_sponsor": "Is there a clear owner or sponsor?",
    "leadership_support": "Is there executive or leadership support for this use case?",
    "skills_and_tools": "Do the team already have the required skills and tools (licenses, environments, data access), or would new training, hires, or purchases be needed?",
    "timeline_or_urgency": "Is there a timeline or urgency?",
}

ALL_QUESTIONS: dict[str, str] = {
    **VALUE_QUESTIONS,
    **FEASIBILITY_QUESTIONS,
    **RISK_QUESTIONS,
    **READINESS_QUESTIONS,
}

CATEGORY_QUESTIONS: dict[str, dict[str, str]] = {
    "value": VALUE_QUESTIONS,
    "feasibility": FEASIBILITY_QUESTIONS,
    "risk": RISK_QUESTIONS,
    "readiness": READINESS_QUESTIONS,
}

# Weights for overall priority
WEIGHTS: dict[str, float] = {
    "value": 0.30,
    "feasibility": 0.25,
    "risk": 0.25,
    "readiness": 0.20,
}


# ---------------------------------------------------------------------------
# Extraction models
# ---------------------------------------------------------------------------


class ExtractedAnswers(BaseModel):
    """Answers extracted (or later filled in) for every scoring question.

    Missing information is represented as ``None`` so the follow-up step can
    ask only unanswered questions.
    """

    # Value
    process_or_task: Optional[str] = None
    time_hours_per_person_per_week: Optional[str] = None
    people_count: Optional[str] = None
    frequency: Optional[str] = None
    outcome_for_roles: Optional[str] = None
    cost_or_revenue_impact: Optional[str] = None

    # Feasibility
    data_or_systems: Optional[str] = None
    data_available_and_clean: Optional[str] = None
    process_clarity: Optional[str] = None
    integrations_required: Optional[str] = None
    technical_blockers: Optional[str] = None

    # Risk
    sensitive_or_regulated_data: Optional[str] = None
    mistake_impact: Optional[str] = None
    compliance_legal_audit: Optional[str] = None
    change_and_resistance: Optional[str] = None

    # Readiness
    owner_or_sponsor: Optional[str] = None
    leadership_support: Optional[str] = None
    skills_and_tools: Optional[str] = None
    timeline_or_urgency: Optional[str] = None

    def answered_keys(self) -> list[str]:
        return [k for k in ALL_QUESTIONS if getattr(self, k) not in (None, "")]

    def missing_keys(self) -> list[str]:
        return [k for k in ALL_QUESTIONS if getattr(self, k) in (None, "")]

    def missing_questions(self) -> dict[str, str]:
        return {k: ALL_QUESTIONS[k] for k in self.missing_keys()}

    def completeness_ratio(self) -> float:
        total = len(ALL_QUESTIONS)
        if total == 0:
            return 0.0
        return len(self.answered_keys()) / total

    def merge(self, other: "ExtractedAnswers") -> "ExtractedAnswers":
        """Return a copy where non-empty values from *other* overwrite ours."""
        data = self.model_dump()
        for key, value in other.model_dump().items():
            if value not in (None, ""):
                data[key] = value
        return ExtractedAnswers.model_validate(data)

    def as_display_dict(self) -> dict[str, str]:
        """Human-readable map of question text → answer (or 'Not provided')."""
        result: dict[str, str] = {}
        for key, question in ALL_QUESTIONS.items():
            value = getattr(self, key)
            result[question] = value if value not in (None, "") else "Not provided"
        return result


class FollowUpQuestion(BaseModel):
    key: str = Field(description="Stable question key from ALL_QUESTIONS")
    question: str = Field(description="Wording to show the user")


class FollowUpBatch(BaseModel):
    questions: list[FollowUpQuestion] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Scoring models
# ---------------------------------------------------------------------------


class ScoreBand(int, Enum):
    VERY_WEAK = 1
    WEAK = 2
    MODERATE = 3
    STRONG = 4
    VERY_STRONG = 5


class CategoryScore(BaseModel):
    score: int = Field(ge=1, le=5, description="Score from 1 (very weak) to 5 (very strong)")
    reasoning: str = Field(description="Short reasoning for the score")
    cited_support: list[str] = Field(
        default_factory=list,
        description="Quotes or paraphrases from user input that support the score; use 'not provided' when missing",
    )
    confidence: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            "Fraction of category questions answered (0–1). "
            "Set by the offline heuristic scorer; optional for LLM scores."
        ),
    )

    @field_validator("score")
    @classmethod
    def _validate_score(cls, v: int) -> int:
        if not 1 <= v <= 5:
            raise ValueError("score must be between 1 and 5")
        return v


class UseCaseScore(BaseModel):
    value: CategoryScore
    feasibility: CategoryScore
    risk: CategoryScore
    readiness: CategoryScore
    overall_priority: float = Field(
        description="Weighted average of category scores (Value 30%, Feasibility 25%, Risk 25%, Readiness 20%)"
    )
    recommendation: str = Field(
        description="Short recommendation, e.g. Proceed / Needs more discovery / High risk – pause"
    )
    completeness_note: str = Field(
        default=(
            "The more complete the information you provide, the more accurate "
            "the score and the higher the chance the use case will succeed."
        )
    )

    @classmethod
    def with_computed_priority(
        cls,
        value: CategoryScore,
        feasibility: CategoryScore,
        risk: CategoryScore,
        readiness: CategoryScore,
        recommendation: str,
    ) -> "UseCaseScore":
        overall = (
            value.score * WEIGHTS["value"]
            + feasibility.score * WEIGHTS["feasibility"]
            + risk.score * WEIGHTS["risk"]
            + readiness.score * WEIGHTS["readiness"]
        )
        return cls(
            value=value,
            feasibility=feasibility,
            risk=risk,
            readiness=readiness,
            overall_priority=round(overall, 2),
            recommendation=recommendation,
        )
