"""Unit tests for quality-aware offline heuristic scoring."""

from __future__ import annotations

from extractor import offline_extract
from models import ExtractedAnswers
from scorer import heuristic_score

SAMPLE = (
    "~6 hours per analyst per week reconciling invoices in SharePoint and email. "
    "Eight AP analysts are affected daily. We want fewer errors and faster close. "
    "Data lives in Dataverse; leadership is supportive."
)


def test_empty_answers_need_discovery_not_high_risk() -> None:
    score = heuristic_score(ExtractedAnswers())
    assert score.overall_priority == 1.0
    assert score.recommendation == "Needs more discovery"
    assert score.risk.score == 1
    assert score.risk.confidence == 0.0
    assert score.value.confidence == 0.0


def test_sample_scores_and_stays_discovery_without_risk_signals() -> None:
    answers = offline_extract(SAMPLE)
    score = heuristic_score(answers)
    # Before quality-aware scoring this sample was 2.60 with Risk=1 from thin form.
    assert score.overall_priority >= 2.6
    assert score.recommendation == "Needs more discovery"
    assert score.value.score >= 4
    assert score.value.confidence is not None and score.value.confidence >= 0.5
    assert score.risk.confidence == 0.0
    assert any("person-hours" in c or "effort" in c for c in score.value.cited_support)


def test_high_risk_pause_only_with_genuine_risk_signals() -> None:
    answers = offline_extract(
        "Automate decisions over customer PII and PHI (HIPAA). "
        "Mistakes are customer-facing and can trigger regulatory fines. "
        "Compliance and audit requirements apply. Users resist change and need training."
    )
    score = heuristic_score(answers)
    assert score.risk.confidence == 1.0
    assert score.risk.score <= 2
    assert score.recommendation == "High risk – pause"
    assert any("sensitive" in c.lower() for c in score.risk.cited_support)


def test_sensitive_with_mitigation_is_safer_than_without() -> None:
    bare = heuristic_score(
        offline_extract("Workflow uses customer PII and confidential financial data.")
    )
    mitigated = heuristic_score(
        offline_extract(
            "Workflow uses customer PII with human review and mitigation safeguards."
        )
    )
    assert mitigated.risk.score >= bare.risk.score


def test_feasibility_drops_for_blockers_and_messy_data() -> None:
    good = heuristic_score(
        ExtractedAnswers(
            data_or_systems="Dataverse",
            data_available_and_clean="clean and accessible",
            process_clarity="documented and standardized",
            integrations_required="Dataverse API",
            technical_blockers="none known",
        )
    )
    bad = heuristic_score(
        ExtractedAnswers(
            data_or_systems="Excel",
            data_available_and_clean="messy siloed spreadsheets",
            process_clarity="ad hoc undocumented",
            integrations_required="Excel",
            technical_blockers="legacy system, no API",
        )
    )
    assert good.feasibility.score > bad.feasibility.score
    assert any("blocker" in c.lower() for c in bad.feasibility.cited_support)


def test_readiness_rises_with_owner_sponsor_urgency() -> None:
    thin = heuristic_score(ExtractedAnswers(timeline_or_urgency="someday"))
    rich = heuristic_score(
        ExtractedAnswers(
            owner_or_sponsor="Jane Doe",
            leadership_support="yes — leadership supportive",
            skills_and_tools="skills/tools already have; licenses in place",
            timeline_or_urgency="urgent this quarter",
        )
    )
    assert rich.readiness.score > thin.readiness.score
    assert rich.readiness.confidence == 1.0


def test_thin_completeness_caps_value_despite_strong_hours() -> None:
    # Only hours+people answered → completeness 2/6; quality cannot inflate past ceiling.
    answers = ExtractedAnswers(
        time_hours_per_person_per_week="20",
        people_count="50",
    )
    score = heuristic_score(answers)
    assert score.value.confidence == round(2 / 6, 2)
    assert score.value.score <= 3  # capped by thin completeness
    assert score.recommendation == "Needs more discovery"


def test_proceed_when_strong_and_complete() -> None:
    answers = ExtractedAnswers(
        process_or_task="Invoice exceptions",
        time_hours_per_person_per_week="6",
        people_count="8",
        frequency="daily",
        outcome_for_roles="fewer errors, time back",
        cost_or_revenue_impact="mentioned: $400k cost savings",
        data_or_systems="SharePoint, Dataverse",
        data_available_and_clean="clean and accessible",
        process_clarity="documented and standardized",
        integrations_required="SharePoint, Dataverse",
        technical_blockers="none known",
        sensitive_or_regulated_data="no sensitive data; internal only",
        mistake_impact="lower impact: low-stakes, internal only, human review",
        compliance_legal_audit="none beyond normal records retention",
        change_and_resistance="minimal change",
        owner_or_sponsor="AP lead",
        leadership_support="yes — executive sponsor supportive",
        skills_and_tools="already have licenses and skills",
        timeline_or_urgency="this quarter",
    )
    score = heuristic_score(answers)
    assert score.recommendation == "Proceed"
    assert score.overall_priority >= 3.2
    assert all(
        c.confidence == 1.0
        for c in (score.value, score.feasibility, score.risk, score.readiness)
    )
