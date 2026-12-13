"""Use-case scoring via LLM with weighted overall priority."""

from __future__ import annotations

import re
from typing import Callable

from models import (
    ALL_QUESTIONS,
    WEIGHTS,
    CategoryScore,
    ExtractedAnswers,
    UseCaseScore,
)
from prompts import COMPLETENESS_NOTE, SCORING_SYSTEM, scoring_user_prompt
from llm import complete_json


VALUE_KEYS = [
    "process_or_task",
    "time_hours_per_person_per_week",
    "people_count",
    "frequency",
    "outcome_for_roles",
    "cost_or_revenue_impact",
]
FEASIBILITY_KEYS = [
    "data_or_systems",
    "data_available_and_clean",
    "process_clarity",
    "integrations_required",
    "technical_blockers",
]
RISK_KEYS = [
    "sensitive_or_regulated_data",
    "mistake_impact",
    "compliance_legal_audit",
    "change_and_resistance",
]
READINESS_KEYS = [
    "owner_or_sponsor",
    "leadership_support",
    "skills_and_tools",
    "timeline_or_urgency",
]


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


# ---------------------------------------------------------------------------
# Offline heuristic scorer (quality-aware, explainable)
# ---------------------------------------------------------------------------


def _filled(answers: ExtractedAnswers, keys: list[str]) -> list[str]:
    return [k for k in keys if getattr(answers, k) not in (None, "")]


def _text(answers: ExtractedAnswers, key: str) -> str:
    return (getattr(answers, key) or "").strip()


def _parse_float(raw: str) -> float | None:
    try:
        return float(re.sub(r"[^\d.]+", "", raw.split()[0]))
    except (ValueError, IndexError):
        return None


def _blend_score(
    *,
    completeness: float,
    quality_delta: float,
) -> int:
    """Blend completeness with quality signals; thin input caps the score.

    Completeness contributes a 1–5 base (1 + ratio*4). Quality nudges that
    base, but the result cannot exceed the completeness ceiling (+0.5 slack
    only when at least half the fields are filled).
    """
    if completeness <= 0:
        return 1
    base = 1.0 + completeness * 4.0
    ceiling = base + (0.5 if completeness >= 0.5 else 0.0)
    raw = base + quality_delta
    capped = max(1.0, min(ceiling, raw))
    # Never exceed 5; never go below 1.
    return int(max(1, min(5, round(capped))))


def _value_quality(answers: ExtractedAnswers) -> tuple[float, list[str], bool]:
    delta = 0.0
    drivers: list[str] = []

    hours = _parse_float(_text(answers, "time_hours_per_person_per_week"))
    people = _parse_float(_text(answers, "people_count"))
    if hours is not None and people is not None:
        weekly = hours * people
        if weekly >= 40:
            delta += 1.2
            drivers.append(f"high effort ~{weekly:.0f} person-hours/week ({hours}h × {people})")
        elif weekly >= 15:
            delta += 0.7
            drivers.append(f"solid effort ~{weekly:.0f} person-hours/week ({hours}h × {people})")
        elif weekly > 0:
            delta += 0.2
            drivers.append(f"modest effort ~{weekly:.0f} person-hours/week")

    freq = _text(answers, "frequency").lower()
    if freq:
        if "daily" in freq or "hourly" in freq:
            delta += 0.3
            drivers.append(f"high frequency ({freq})")
        elif "weekly" in freq:
            delta += 0.15
            drivers.append(f"weekly frequency ({freq})")

    outcomes = _text(answers, "outcome_for_roles")
    if outcomes:
        delta += 0.25
        drivers.append(f"named outcomes: {outcomes}")

    cost = _text(answers, "cost_or_revenue_impact")
    if cost:
        if re.search(r"\$|\bsavings?\b|\brevenue\b|\bROI\b", cost, re.I):
            delta += 0.6
            drivers.append(f"measured cost/revenue signal: {cost}")
        else:
            delta += 0.2
            drivers.append(f"cost/revenue note: {cost}")

    return delta, drivers, False


def _feasibility_quality(answers: ExtractedAnswers) -> tuple[float, list[str], bool]:
    delta = 0.0
    drivers: list[str] = []

    data_q = _text(answers, "data_available_and_clean")
    if data_q:
        if re.search(r"clean|accessible|available|well[- ]structured", data_q, re.I):
            if not re.search(r"messy|siloed|spreadsheet|gaps|noisy|inconsistent", data_q, re.I):
                delta += 0.7
                drivers.append(f"favorable data quality: {data_q}")
            else:
                delta -= 0.2
                drivers.append(f"mixed data quality: {data_q}")
        if re.search(r"messy|siloed|spreadsheet|gaps|noisy|inconsistent|not available", data_q, re.I):
            delta -= 0.8
            drivers.append(f"data quality concern: {data_q}")

    process = _text(answers, "process_clarity")
    if process:
        if re.search(r"documented|standardized|clear process|SOP", process, re.I):
            delta += 0.6
            drivers.append(f"clear process: {process}")
        if re.search(r"ad\s*hoc|undocumented|tribal|informal|varies", process, re.I):
            delta -= 0.7
            drivers.append(f"unclear process: {process}")

    systems = _text(answers, "data_or_systems") or _text(answers, "integrations_required")
    if systems:
        delta += 0.25
        drivers.append(f"systems identified: {systems}")

    blockers = _text(answers, "technical_blockers")
    if blockers:
        if re.search(r"none|no known|n/a|not aware", blockers, re.I):
            delta += 0.4
            drivers.append(f"no known blockers: {blockers}")
        else:
            delta -= 0.9
            drivers.append(f"named blockers lower feasibility: {blockers}")

    return delta, drivers, False


def _risk_quality(answers: ExtractedAnswers) -> tuple[float, list[str], bool]:
    """Return (delta, drivers, genuine_high_risk).

    Risk polarity: higher score = safer. Negative delta lowers the safer score.
    ``genuine_high_risk`` is True only when answered risk fields show real danger.
    """
    delta = 0.0
    drivers: list[str] = []
    danger_hits = 0
    safety_hits = 0

    sensitive = _text(answers, "sensitive_or_regulated_data")
    if sensitive:
        negated = bool(
            re.search(r"\b(?:no|not|without|none)\b.*\b(?:sensitive|PII|PHI|regulated)\b", sensitive, re.I)
            or re.search(r"\b(?:no|none|not applicable|n/a)\b", sensitive, re.I)
        )
        has_mitigation = bool(
            re.search(r"mitigation|human review|safeguard|redact", sensitive, re.I)
        )
        has_sensitive = bool(
            re.search(
                r"\bPII\b|\bPHI\b|\bHIPAA\b|\bGDPR\b|\bSOX\b|confidential|"
                r"customer data|financial data|sensitive|regulated",
                sensitive,
                re.I,
            )
        )
        if negated and not re.search(r"\binvolves\b", sensitive, re.I):
            delta += 0.5
            safety_hits += 1
            drivers.append(f"no sensitive/regulated data indicated: {sensitive}")
        elif has_sensitive:
            if has_mitigation:
                delta -= 0.4
                drivers.append(f"sensitive data with mitigation: {sensitive}")
            else:
                delta -= 1.2
                danger_hits += 1
                drivers.append(f"sensitive data without mitigation: {sensitive}")

    impact = _text(answers, "mistake_impact")
    if impact:
        if re.search(r"higher impact|customer-facing|regulatory fine|safety|financial loss", impact, re.I):
            delta -= 1.0
            danger_hits += 1
            drivers.append(f"high mistake impact: {impact}")
        if re.search(r"lower impact|low-stakes|internal only|human review|easily reversible", impact, re.I):
            delta += 0.8
            safety_hits += 1
            drivers.append(f"contained mistake impact: {impact}")

    compliance = _text(answers, "compliance_legal_audit")
    if compliance:
        if re.search(r"\b(?:none|no|n/a|not applicable|no known)\b", compliance, re.I):
            delta += 0.3
            safety_hits += 1
            drivers.append(f"no material compliance load: {compliance}")
        else:
            delta -= 0.7
            danger_hits += 1
            drivers.append(f"compliance/audit load: {compliance}")

    change = _text(answers, "change_and_resistance")
    if change:
        if re.search(r"resistance|training needed|adoption|new ways|unprepared|pushback", change, re.I):
            delta -= 0.6
            danger_hits += 1
            drivers.append(f"change/adoption risk: {change}")
        if re.search(r"minimal change|little change|low change", change, re.I):
            delta += 0.4
            safety_hits += 1
            drivers.append(f"low change burden: {change}")

    genuine_high_risk = danger_hits >= 1 and delta <= -0.8
    return delta, drivers, genuine_high_risk


def _readiness_quality(answers: ExtractedAnswers) -> tuple[float, list[str], bool]:
    delta = 0.0
    drivers: list[str] = []

    owner = _text(answers, "owner_or_sponsor")
    if owner:
        delta += 0.6
        drivers.append(f"named owner/sponsor: {owner}")

    leadership = _text(answers, "leadership_support")
    if leadership:
        if re.search(r"yes|supportive|sponsor|executive", leadership, re.I):
            delta += 0.7
            drivers.append(f"leadership support: {leadership}")
        elif re.search(r"no|unclear|unknown|weak", leadership, re.I):
            delta -= 0.5
            drivers.append(f"weak leadership support: {leadership}")

    skills = _text(answers, "skills_and_tools")
    if skills:
        if re.search(r"already have|in place|ready|available", skills, re.I):
            delta += 0.5
            drivers.append(f"skills/tools ready: {skills}")
        if re.search(r"need training|hire|purchase|required|no .*licenses", skills, re.I):
            delta -= 0.5
            drivers.append(f"skills/tools gap: {skills}")

    timeline = _text(answers, "timeline_or_urgency")
    if timeline:
        if re.search(r"urgent|this quarter|Q[1-4]|deadline", timeline, re.I):
            delta += 0.4
            drivers.append(f"urgency/timeline: {timeline}")
        else:
            delta += 0.2
            drivers.append(f"timeline noted: {timeline}")

    return delta, drivers, False


def _category_result(
    answers: ExtractedAnswers,
    keys: list[str],
    label: str,
    quality_fn: Callable[[ExtractedAnswers], tuple[float, list[str], bool]],
) -> tuple[CategoryScore, bool]:
    filled = _filled(answers, keys)
    filled_set = set(filled)
    completeness = len(filled) / len(keys) if keys else 0.0
    quality_delta, drivers, genuine_flag = quality_fn(answers)

    score = _blend_score(completeness=completeness, quality_delta=quality_delta)

    citations = [
        f"{ALL_QUESTIONS[k]}: {getattr(answers, k)}"
        for k in filled
    ]
    for k in keys:
        if k not in filled_set:
            citations.append(f"{ALL_QUESTIONS[k]}: not provided")
    # Prefer phrase drivers that explain the quality nudge.
    cited = []
    for driver in drivers:
        cited.append(driver)
    for cite in citations:
        if cite not in cited:
            cited.append(cite)

    if not cited:
        cited = ["not provided"]

    driver_text = "; ".join(drivers) if drivers else "no strong quality signals"
    reasoning = (
        f"{label}: {len(filled)}/{len(keys)} fields answered "
        f"(confidence {completeness:.0%}). "
        f"Quality signals: {driver_text}. "
        f"Score blends completeness with those signals "
        f"(thin input still caps the score)."
    )
    return (
        CategoryScore(
            score=score,
            reasoning=reasoning,
            cited_support=cited[:8],
            confidence=round(completeness, 2),
        ),
        genuine_flag,
    )


def _recommend(
    *,
    overall: float,
    answers: ExtractedAnswers,
    risk_score: int,
    genuine_high_risk: bool,
    confidences: list[float],
) -> str:
    """Distinguish thin discovery from genuinely risky use cases."""
    completeness = answers.completeness_ratio()
    mean_confidence = sum(confidences) / len(confidences) if confidences else 0.0
    thin = completeness < 0.4 or mean_confidence < 0.35

    if genuine_high_risk and risk_score <= 2:
        return "High risk – pause"
    if thin:
        return "Needs more discovery"
    if overall >= 4.0 and mean_confidence >= 0.6:
        return "Proceed"
    if overall >= 3.2 and mean_confidence >= 0.5:
        return "Proceed"
    return "Needs more discovery"


def heuristic_score(answers: ExtractedAnswers) -> UseCaseScore:
    """Deterministic offline scorer (no API key required).

    Quality-aware: within each category, answer content can raise or lower
    the score. Completeness still caps thin input. Risk polarity is
    higher = safer. Recommendation uses 'High risk – pause' only when risk
    fields show genuine danger — sparse forms get 'Needs more discovery'.
    """
    value, _ = _category_result(answers, VALUE_KEYS, "Value", _value_quality)
    feasibility, _ = _category_result(
        answers, FEASIBILITY_KEYS, "Feasibility", _feasibility_quality
    )
    risk, genuine_high_risk = _category_result(
        answers, RISK_KEYS, "Risk", _risk_quality
    )
    readiness, _ = _category_result(
        answers, READINESS_KEYS, "Readiness", _readiness_quality
    )

    overall = (
        value.score * WEIGHTS["value"]
        + feasibility.score * WEIGHTS["feasibility"]
        + risk.score * WEIGHTS["risk"]
        + readiness.score * WEIGHTS["readiness"]
    )
    confidences = [
        c.confidence or 0.0 for c in (value, feasibility, risk, readiness)
    ]
    rec = _recommend(
        overall=overall,
        answers=answers,
        risk_score=risk.score,
        genuine_high_risk=genuine_high_risk,
        confidences=confidences,
    )

    return UseCaseScore(
        value=value,
        feasibility=feasibility,
        risk=risk,
        readiness=readiness,
        overall_priority=round(overall, 2),
        recommendation=rec,
        completeness_note=COMPLETENESS_NOTE,
    )
