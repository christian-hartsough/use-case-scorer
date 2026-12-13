"""Streamlit AppTest covering the offline happy path."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")

SAMPLE = (
    "~6 hours per analyst per week reconciling invoices in SharePoint and email. "
    "Eight AP analysts are affected daily. We want fewer errors and faster close. "
    "Data lives in Dataverse; leadership is supportive."
)


def test_offline_describe_extract_score_flow() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    # Enable offline mode in the sidebar.
    offline = next(c for c in at.sidebar.checkbox if "offline" in c.label.lower())
    offline.check()
    at.run()

    assert any("Offline estimate" in w.value for w in at.warning)

    # Paste sample and extract.
    at.text_area[0].set_value(SAMPLE)
    at.run()
    extract_btn = next(b for b in at.button if "Extract" in b.label)
    extract_btn.click().run()

    assert at.session_state.stage == "followup"
    assert at.session_state.answers is not None
    assert len(at.session_state.answers.answered_keys()) >= 6
    assert any("Offline estimate" in w.value for w in at.warning)
    # Extracted answers editor should emphasize editing in offline mode.
    assert any(
        "keyword-based" in i.value.lower() or "edit any field" in i.value.lower()
        for i in at.info
    )

    score_btn = next(b for b in at.button if b.label == "Score anyway")
    score_btn.click().run()

    assert at.session_state.stage == "results"
    score = at.session_state.score
    assert score is not None
    assert score.overall_priority >= 2.6
    assert score.recommendation == "Needs more discovery"
    assert score.value.confidence is not None
    assert any("Offline estimate" in w.value for w in at.warning)
