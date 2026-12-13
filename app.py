"""Use-Case Scoring Streamlit app.

Flow: free-text → extract → ask only missing questions → score anytime
(including “Score anyway”). Secrets come from env / Streamlit secrets only.
"""

from __future__ import annotations

import traceback

import streamlit as st

from extractor import (
    apply_manual_edits,
    extract_answers,
    generate_followups,
    merge_user_reply,
    offline_extract,
    offline_merge_reply,
)
from llm import LLMError, provider_status
from models import (
    ALL_QUESTIONS,
    CATEGORY_QUESTIONS,
    WEIGHTS,
    ExtractedAnswers,
    FollowUpQuestion,
    UseCaseScore,
)
from prompts import COMPLETENESS_NOTE
from scorer import heuristic_score, score_use_case

st.set_page_config(
    page_title="Use-Case Scorer",
    page_icon="◎",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

DEFAULTS: dict = {
    "stage": "describe",  # describe | followup | results
    "free_text": "",
    "answers": None,
    "followups": [],
    "pending_keys": [],
    "messages": [],
    "score": None,
    "error": None,
    "use_heuristic": False,
}


def init_state() -> None:
    for key, value in DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value if key != "answers" else None


def reset_conversation() -> None:
    for key, value in DEFAULTS.items():
        st.session_state[key] = value if key != "answers" else None
    st.session_state.pop("_pending_editor_sync", None)
    st.session_state.pop("_clear_followup_reply", None)
    for key in ALL_QUESTIONS:
        st.session_state.pop(f"edit_{key}", None)
    st.session_state.pop("followup_reply", None)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def answers() -> ExtractedAnswers:
    current = st.session_state.answers
    if current is None:
        current = ExtractedAnswers()
        st.session_state.answers = current
    return current


def sync_editor_widgets(a: ExtractedAnswers) -> None:
    """Write answer values into edit_* widget keys (must run before widgets)."""
    for key in ALL_QUESTIONS:
        st.session_state[f"edit_{key}"] = getattr(a, key) or ""


def queue_editor_sync(a: ExtractedAnswers) -> None:
    """Defer editor sync to the next run, before widgets are instantiated."""
    st.session_state["_pending_editor_sync"] = a.model_dump()


def apply_pending_editor_sync() -> None:
    pending = st.session_state.pop("_pending_editor_sync", None)
    if pending is None:
        return
    sync_editor_widgets(ExtractedAnswers.model_validate(pending))


OFFLINE_BANNER = (
    "Offline estimate: keyword-based, not AI. Add an API key for a full analysis."
)
OFFLINE_EXPLAINER = (
    "Offline mode scans your text for fixed phrases (hours, headcount, systems, "
    "sensitive data, compliance, savings, process clarity, skills/tools, and more), "
    "then scores each category by blending how many questions were answered with "
    "quality signals in those answers. Risk is scored so higher = safer. "
    "Edit any extracted field below and re-score — keyword extraction is a starting "
    "point, not a final answer."
)


def completeness_banner() -> None:
    st.info(COMPLETENESS_NOTE)


def offline_mode_active() -> bool:
    return bool(st.session_state.use_heuristic)


def render_offline_banner() -> None:
    if not offline_mode_active():
        return
    st.warning(OFFLINE_BANNER)
    with st.expander("How offline mode works", expanded=False):
        st.write(OFFLINE_EXPLAINER)


def render_provider_sidebar() -> None:
    status = provider_status()
    st.sidebar.header("LLM settings")
    st.sidebar.caption(
        "API keys are read from environment variables or Streamlit secrets "
        "(`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, optional `LLM_PROVIDER`, "
        "`OPENAI_MODEL`, `ANTHROPIC_MODEL`). Never hard-code keys."
    )
    st.sidebar.write(f"**Provider:** `{status['provider']}`")
    st.sidebar.write(f"**Model:** `{status['model']}`")
    st.sidebar.write(
        f"OpenAI key set: {'yes' if status['openai_key_set'] else 'no'}  \n"
        f"Anthropic key set: {'yes' if status['anthropic_key_set'] else 'no'}"
    )
    st.session_state.use_heuristic = st.sidebar.checkbox(
        "Use offline heuristic scorer (no API)",
        value=st.session_state.use_heuristic,
        help="Uses keyword/regex extraction and a deterministic scorer — no API key required.",
    )
    if st.session_state.use_heuristic:
        st.sidebar.caption(
            "Offline: keyword-based estimate (not AI). "
            "Edit extracted answers, then score or re-score."
        )
    if st.sidebar.button("Start over", use_container_width=True):
        reset_conversation()
        st.rerun()


def answered_missing_counts(a: ExtractedAnswers) -> tuple[int, int, float]:
    answered = len(a.answered_keys())
    total = len(ALL_QUESTIONS)
    return answered, total - answered, a.completeness_ratio()


def render_completeness_meter(
    a: ExtractedAnswers,
    *,
    allow_score_anyway: bool = True,
) -> None:
    answered, missing, ratio = answered_missing_counts(a)
    st.progress(ratio, text=f"Completeness: {answered}/{answered + missing} fields answered")
    if missing:
        if allow_score_anyway:
            st.caption(
                f"{missing} question(s) still open — you can answer them or click **Score anyway**."
            )
        else:
            st.caption(
                f"{missing} question(s) were open at scoring time. "
                "Refine answers to improve accuracy."
            )


def render_answers_editor(a: ExtractedAnswers) -> ExtractedAnswers:
    """Show extracted answers for correction; return updated model."""
    st.subheader("Extracted answers")
    if offline_mode_active():
        st.info(
            "Offline extraction is keyword-based — **edit any field below**, then "
            "click **Score anyway** or **Score again** to re-score with your corrections."
        )
    else:
        st.caption("Review and correct anything the agent got wrong before scoring.")
    edits: dict[str, str] = {}
    for category, questions in CATEGORY_QUESTIONS.items():
        with st.expander(category.title(), expanded=(category == "value")):
            for key, question in questions.items():
                widget_key = f"edit_{key}"
                # Prefer session_state (kept in sync after programmatic merges).
                # Seed once so we never pass value= alongside an existing key.
                if widget_key not in st.session_state:
                    st.session_state[widget_key] = getattr(a, key) or ""
                edits[key] = st.text_area(
                    question,
                    key=widget_key,
                    height=68,
                )
    return apply_manual_edits(a, edits)


def run_score(a: ExtractedAnswers) -> UseCaseScore:
    if st.session_state.use_heuristic:
        return heuristic_score(a)
    return score_use_case(a, free_text=st.session_state.free_text or None)


def _category_confidence(cat) -> float | None:
    if cat.confidence is not None:
        return float(cat.confidence)
    return None


def render_score(score: UseCaseScore) -> None:
    st.subheader("Score results")
    if offline_mode_active():
        st.caption(
            "Offline estimate — keyword-based scoring with per-category confidence "
            "from how many questions were answered."
        )
    c1, c2, c3 = st.columns(3)
    c1.metric("Overall priority", f"{score.overall_priority:.2f} / 5")
    c2.metric("Recommendation", score.recommendation)
    answered, missing, ratio = answered_missing_counts(answers())
    c3.metric("Input completeness", f"{ratio:.0%} ({answered}/{answered + missing})")

    st.caption(
        "Weights — "
        f"Value {WEIGHTS['value']:.0%}, "
        f"Feasibility {WEIGHTS['feasibility']:.0%}, "
        f"Risk {WEIGHTS['risk']:.0%}, "
        f"Readiness {WEIGHTS['readiness']:.0%}."
    )

    cats = [
        ("Value", score.value),
        ("Feasibility", score.feasibility),
        ("Risk", score.risk),
        ("Readiness", score.readiness),
    ]
    cols = st.columns(4)
    for col, (name, cat) in zip(cols, cats):
        with col:
            st.markdown(f"**{name}**")
            st.markdown(f"### {cat.score} / 5")
            conf = _category_confidence(cat)
            if conf is not None:
                st.progress(conf, text=f"Confidence {conf:.0%} (fields answered)")
            st.write(cat.reasoning)
            if cat.cited_support:
                st.markdown("Cited support:")
                for cite in cat.cited_support:
                    st.markdown(f"- {cite}")

    completeness_banner()


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------


def stage_describe() -> None:
    st.title("Use-Case Scorer")
    render_offline_banner()
    completeness_banner()
    st.write(
        "Describe an AI or automation use case in free text. "
        "The agent extracts what it can, asks only for what is missing, "
        "and scores Value, Feasibility, Risk, and Readiness."
    )
    if offline_mode_active():
        st.caption(
            "Tip: after extraction, review and edit the answers — offline mode "
            "relies on keywords and you can correct anything before scoring."
        )

    text = st.text_area(
        "Use-case description",
        value=st.session_state.free_text,
        height=220,
        placeholder=(
            "Example: We spend ~6 hours per analyst per week manually "
            "reconciling invoice exceptions in SharePoint and email. "
            "Eight AP analysts are affected daily. We want fewer errors "
            "and faster close. Data lives in Dataverse; leadership is supportive…"
        ),
    )

    col_a, col_b = st.columns([1, 1])
    extract_clicked = col_a.button("Extract & continue", type="primary", use_container_width=True)
    score_now = col_b.button("Score anyway", use_container_width=True)

    if extract_clicked or score_now:
        st.session_state.free_text = text or ""
        if not (text or "").strip():
            st.warning("Please enter a use-case description first.")
            return
        try:
            with st.spinner("Extracting answers from your description…"):
                if st.session_state.use_heuristic:
                    extracted = offline_extract(text)
                else:
                    extracted = extract_answers(text)
            st.session_state.answers = extracted
            # Safe here: edit_* widgets are not mounted on the describe stage.
            sync_editor_widgets(extracted)
            st.session_state.messages = [
                {"role": "user", "content": text},
                {
                    "role": "assistant",
                    "content": (
                        f"Extracted {len(extracted.answered_keys())} of "
                        f"{len(ALL_QUESTIONS)} fields."
                    ),
                },
            ]
            if score_now:
                with st.spinner("Scoring…"):
                    st.session_state.score = run_score(extracted)
                st.session_state.stage = "results"
            else:
                if st.session_state.use_heuristic:
                    missing = extracted.missing_keys()
                    st.session_state.followups = [
                        FollowUpQuestion(key=k, question=ALL_QUESTIONS[k]).model_dump()
                        for k in missing
                    ]
                    st.session_state.pending_keys = missing
                else:
                    with st.spinner("Finding remaining questions…"):
                        batch = generate_followups(extracted)
                    st.session_state.followups = [q.model_dump() for q in batch.questions]
                    st.session_state.pending_keys = [q.key for q in batch.questions]
                st.session_state.stage = "followup"
            st.session_state.error = None
            st.rerun()
        except LLMError as exc:
            st.session_state.error = str(exc)
            st.error(str(exc))
        except Exception as exc:
            st.session_state.error = str(exc)
            st.error(f"Unexpected error: {exc}")
            st.code(traceback.format_exc())


def stage_followup() -> None:
    apply_pending_editor_sync()
    if st.session_state.pop("_clear_followup_reply", False):
        st.session_state.followup_reply = ""
    st.title("Follow-up questions")
    render_offline_banner()
    completeness_banner()
    a = answers()
    render_completeness_meter(a)

    followups = st.session_state.followups or []
    if followups:
        st.write("Answer any of the questions below, or score with what you have.")
        for item in followups:
            st.markdown(f"- **{item['question']}**")
    else:
        st.success("All outlined questions appear to be covered. You can score now.")

    reply = st.text_area(
        "Your answers (free text is fine)",
        height=160,
        placeholder="Address as many of the open questions as you can…",
        key="followup_reply",
    )
    st.caption(
        "Free-text replies are applied when you click **Submit answers** or **Score anyway**."
    )

    updated = render_answers_editor(a)
    st.session_state.answers = updated

    c1, c2, c3 = st.columns(3)
    submit_followups = c1.button("Submit answers", type="primary", use_container_width=True)
    score_anyway = c2.button("Score anyway", use_container_width=True)
    back = c3.button("Back to description", use_container_width=True)

    if back:
        st.session_state.stage = "describe"
        st.rerun()

    def _merge_followup_reply(base: ExtractedAnswers, text: str) -> ExtractedAnswers:
        if not (text or "").strip():
            return base
        if st.session_state.use_heuristic:
            return offline_merge_reply(base, text)
        return merge_user_reply(
            base,
            text,
            target_keys=st.session_state.pending_keys or None,
        )

    if submit_followups:
        try:
            with st.spinner("Updating extracted answers…"):
                merged = _merge_followup_reply(updated, reply)
            st.session_state.answers = merged
            queue_editor_sync(merged)
            st.session_state.messages.append({"role": "user", "content": reply or "(edits only)"})
            if st.session_state.use_heuristic:
                missing = merged.missing_keys()
                st.session_state.followups = [
                    FollowUpQuestion(key=k, question=ALL_QUESTIONS[k]).model_dump()
                    for k in missing
                ]
                st.session_state.pending_keys = missing
            else:
                with st.spinner("Checking remaining gaps…"):
                    batch = generate_followups(merged)
                st.session_state.followups = [q.model_dump() for q in batch.questions]
                st.session_state.pending_keys = [q.key for q in batch.questions]
            st.session_state["_clear_followup_reply"] = True
            st.rerun()
        except LLMError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Unexpected error: {exc}")
            st.code(traceback.format_exc())

    if score_anyway:
        try:
            # Persist editor changes and any typed follow-up reply first
            scored_answers = _merge_followup_reply(updated, reply)
            st.session_state.answers = scored_answers
            queue_editor_sync(scored_answers)
            with st.spinner("Scoring…"):
                st.session_state.score = run_score(scored_answers)
            st.session_state.stage = "results"
            st.rerun()
        except LLMError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Unexpected error: {exc}")
            st.code(traceback.format_exc())


def stage_results() -> None:
    st.title("Use-case score")
    render_offline_banner()
    completeness_banner()
    a = answers()
    render_completeness_meter(a, allow_score_anyway=False)
    if offline_mode_active():
        st.caption(
            "You can **Refine answers** to edit extracted fields, then **Score again**."
        )

    score = st.session_state.score
    if score is None:
        st.warning("No score yet.")
    else:
        # Re-hydrate if stored as dict
        if isinstance(score, dict):
            score = UseCaseScore.model_validate(score)
            st.session_state.score = score
        render_score(score)

    with st.expander("Final answers used for scoring", expanded=False):
        for question, value in a.as_display_dict().items():
            st.markdown(f"**{question}**  \n{value}")

    c1, c2 = st.columns(2)
    if c1.button("Refine answers", use_container_width=True):
        st.session_state.stage = "followup"
        st.rerun()
    if c2.button("Score again", type="primary", use_container_width=True):
        try:
            with st.spinner("Re-scoring…"):
                st.session_state.score = run_score(a)
            st.rerun()
        except LLMError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Unexpected error: {exc}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    init_state()
    render_provider_sidebar()
    stage = st.session_state.stage
    if stage == "describe":
        stage_describe()
    elif stage == "followup":
        stage_followup()
    elif stage == "results":
        stage_results()
    else:
        st.session_state.stage = "describe"
        st.rerun()


if __name__ == "__main__":
    main()
