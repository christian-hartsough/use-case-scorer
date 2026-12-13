"""Unit tests for offline keyword extraction."""

from __future__ import annotations

from extractor import offline_extract, offline_merge_reply

SAMPLE = (
    "~6 hours per analyst per week reconciling invoices in SharePoint and email. "
    "Eight AP analysts are affected daily. We want fewer errors and faster close. "
    "Data lives in Dataverse; leadership is supportive."
)


def test_sample_extracts_core_value_and_systems() -> None:
    answers = offline_extract(SAMPLE)
    assert answers.time_hours_per_person_per_week == "6"
    assert answers.people_count == "8"
    assert answers.frequency == "daily"
    assert answers.outcome_for_roles is not None
    assert "fewer errors" in answers.outcome_for_roles
    assert answers.data_or_systems is not None
    assert "SharePoint" in answers.data_or_systems
    assert "Dataverse" in answers.data_or_systems
    assert answers.leadership_support is not None
    assert "supportive" in answers.leadership_support.lower()


def test_extracts_sensitive_and_regulated_data() -> None:
    text = (
        "This workflow touches customer PII and PHI under HIPAA and GDPR. "
        "Financial data is confidential."
    )
    answers = offline_extract(text)
    assert answers.sensitive_or_regulated_data is not None
    blob = answers.sensitive_or_regulated_data
    for token in ("PII", "PHI", "HIPAA", "GDPR", "confidential", "financial"):
        assert token.lower() in blob.lower() or token in blob


def test_extracts_mistake_impact_high_and_low() -> None:
    high = offline_extract(
        "This is customer-facing; a mistake could mean a regulatory fine or financial loss."
    )
    assert high.mistake_impact is not None
    assert "higher impact" in high.mistake_impact
    assert "customer-facing" in high.mistake_impact

    low = offline_extract(
        "Low-stakes internal only process with human review before anything ships."
    )
    assert low.mistake_impact is not None
    assert "lower impact" in low.mistake_impact
    assert "low-stakes" in low.mistake_impact.lower() or "human review" in low.mistake_impact.lower()


def test_extracts_compliance_change_cost_data_process_skills() -> None:
    text = (
        "Estimated cost savings of $250k and revenue impact. Data is messy and siloed "
        "in spreadsheets; the process is ad hoc and undocumented. Compliance and audit "
        "requirements apply. Users will resist change and need training. "
        "Team already have licenses; environment ready. Timeline is urgent this quarter. "
        "Owner is Jane Doe."
    )
    answers = offline_extract(text)
    assert answers.cost_or_revenue_impact is not None
    assert "$250k" in answers.cost_or_revenue_impact or "savings" in answers.cost_or_revenue_impact.lower()
    assert answers.data_available_and_clean is not None
    assert any(
        w in answers.data_available_and_clean.lower()
        for w in ("messy", "siloed", "spreadsheet")
    )
    assert answers.process_clarity is not None
    assert "ad hoc" in answers.process_clarity.lower() or "undocumented" in answers.process_clarity.lower()
    assert answers.compliance_legal_audit is not None
    assert "compliance" in answers.compliance_legal_audit.lower()
    assert answers.change_and_resistance is not None
    assert "resist" in answers.change_and_resistance.lower() or "training" in answers.change_and_resistance.lower()
    assert answers.skills_and_tools is not None
    assert answers.timeline_or_urgency is not None
    assert answers.owner_or_sponsor is not None


def test_sensitive_notes_mitigation_when_present() -> None:
    answers = offline_extract(
        "Handles PII with human review and mitigation safeguards in place."
    )
    assert answers.sensitive_or_regulated_data is not None
    assert "mitigation" in answers.sensitive_or_regulated_data.lower()


def test_empty_text_returns_empty_answers() -> None:
    answers = offline_extract("   ")
    assert answers.answered_keys() == []


def test_offline_merge_preserves_process_and_fills_gaps() -> None:
    base = offline_extract(SAMPLE)
    merged = offline_merge_reply(
        base,
        "Data is clean and accessible. Process is documented and standardized. "
        "No known technical blockers.",
    )
    assert merged.process_or_task == base.process_or_task
    assert merged.data_available_and_clean is not None
    assert merged.process_clarity is not None
    assert merged.technical_blockers is not None
