"""LLM extraction and follow-up question generation."""

from __future__ import annotations

import re
from typing import Iterable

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


# ---------------------------------------------------------------------------
# Offline keyword helpers (deterministic, unit-testable)
# ---------------------------------------------------------------------------

WORD_NUMBERS = {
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

SYSTEM_NAMES = (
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
)


def _find_phrases(text: str, patterns: Iterable[tuple[str, str]]) -> list[str]:
    """Return unique human labels for regex patterns that match *text*."""
    hits: list[str] = []
    for pattern, label in patterns:
        if re.search(pattern, text, re.I):
            if label not in hits:
                hits.append(label)
    return hits


def _join_hits(hits: list[str], *, prefix: str | None = None) -> str | None:
    if not hits:
        return None
    body = ", ".join(hits)
    return f"{prefix}: {body}" if prefix else body


def extract_answers(user_text: str) -> ExtractedAnswers:
    """Extract structured answers from a free-text use-case description."""
    return complete_json(
        system=EXTRACTION_SYSTEM,
        user=extraction_user_prompt(user_text),
        schema=ExtractedAnswers,
    )


def offline_extract(user_text: str) -> ExtractedAnswers:
    """Best-effort keyword/regex extraction for offline mode (no API).

    Fills Value, Feasibility, Risk, and Readiness fields when the text
    contains clear supporting phrases. Deterministic and side-effect free.
    """
    text = (user_text or "").strip()
    data: dict[str, str | None] = {key: None for key in ALL_QUESTIONS}
    if not text:
        return ExtractedAnswers()

    data["process_or_task"] = text[:500]

    # --- Value: time / people / frequency / outcomes / cost ----------------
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
        data["people_count"] = WORD_NUMBERS.get(raw.lower(), raw)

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

    outcomes: list[str] = []
    if re.search(r"fewer errors|less errors|error reduction", text, re.I):
        outcomes.append("fewer errors")
    faster = re.search(r"faster\s+\w+", text, re.I)
    if faster:
        outcomes.append(faster.group(0).lower())
    if re.search(r"time back|save time|time saved", text, re.I):
        outcomes.append("time back")
    if re.search(r"\brevenue\b|\bcompliance\b", text, re.I):
        hit = re.search(r"revenue|compliance", text, re.I)
        if hit and hit.group(0).lower() not in outcomes:
            outcomes.append(hit.group(0).lower())
    if outcomes:
        data["outcome_for_roles"] = ", ".join(dict.fromkeys(outcomes))

    cost_hits = _find_phrases(
        text,
        (
            (r"\$\s?\d[\d,]*(?:\.\d+)?(?:\s*(?:k|m|million|thousand))?", "dollar amount"),
            (r"\b(?:cost\s+savings?|save[sd]?\s+\$|annual\s+savings?|savings?\s+of)\b", "cost savings"),
            (r"\b(?:revenue\s+(?:impact|uplift|increase)|increase\s+revenue)\b", "revenue impact"),
            (r"\bROI\b|\breturn on investment\b", "ROI"),
        ),
    )
    # Capture a concrete dollar figure when present for a richer answer.
    dollar = re.search(
        r"\$\s?\d[\d,]*(?:\.\d+)?(?:\s*(?:k|m|million|thousand))?",
        text,
        re.I,
    )
    if dollar and dollar.group(0) not in cost_hits:
        cost_hits.insert(0, dollar.group(0).strip())
    data["cost_or_revenue_impact"] = _join_hits(cost_hits, prefix="mentioned")

    # --- Feasibility: systems / data quality / process / blockers ----------
    systems: list[str] = []
    for name in SYSTEM_NAMES:
        if re.search(rf"\b{re.escape(name)}\b", text, re.I):
            systems.append(name)
    if systems:
        joined = ", ".join(dict.fromkeys(systems))
        data["data_or_systems"] = joined
        data["integrations_required"] = joined

    data_quality_hits = _find_phrases(
        text,
        (
            (r"\bclean\b(?:\s+and\s+accessible)?|\baccessible\b(?:\s+and\s+clean)?|\bwell[- ]structured\b", "clean/accessible"),
            (r"\bmessy\b|\bnoisy\b|\binconsistent\b", "messy"),
            (r"\bsiloed\b|\bdata\s+silos?\b", "siloed"),
            (r"\bspreadsheets?\b|\bexcel\s+files?\b|\bcsv\s+exports?\b", "spreadsheets"),
            (r"\bnot\s+available\b|\bmissing\s+data\b|\bno\s+single\s+source\b", "data gaps"),
            (r"\balready\s+available\b|\bdata\s+(?:is\s+)?available\b", "available"),
        ),
    )
    data["data_available_and_clean"] = _join_hits(
        data_quality_hits, prefix="data quality cues"
    )

    process_hits = _find_phrases(
        text,
        (
            (r"\bdocumented\b|\bprocess\s+documentation\b", "documented"),
            (r"\bstandardized\b|\bstandard\s+operating\s+procedure|\bSOP\b", "standardized"),
            (r"\bad\s*hoc\b|\binformal\b|\bvaries\s+by\s+(?:person|team|analyst)\b", "ad hoc"),
            (r"\btribal\s+knowledge\b|\bundocumented\b", "undocumented"),
            (r"\bclear\s+process\b|\bwell[- ]defined\s+process\b", "clear process"),
        ),
    )
    data["process_clarity"] = _join_hits(process_hits, prefix="process cues")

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
    else:
        blocker_hits = _find_phrases(
            text,
            (
                (r"\blegacy\s+system\b", "legacy system"),
                (r"\bno\s+API\b|\black\s+of\s+APIs?\b", "no API"),
                (r"\baccess\s+(?:is\s+)?restricted\b|\bpermission\s+issues?\b", "access restricted"),
                (r"\btechnical\s+blocker", "technical blocker"),
            ),
        )
        if blocker_hits:
            data["technical_blockers"] = _join_hits(blocker_hits, prefix="blockers")

    # --- Risk: sensitive data / mistake impact / compliance / change -------
    sensitive_hits = _find_phrases(
        text,
        (
            (r"\bPII\b|\bpersonally\s+identifiable\b", "PII"),
            (r"\bPHI\b|\bprotected\s+health\b", "PHI"),
            (r"\bHIPAA\b", "HIPAA"),
            (r"\bGDPR\b", "GDPR"),
            (r"\bSOX\b|\bSarbanes[- ]Oxley\b", "SOX"),
            (r"\bconfidential\b", "confidential"),
            (r"\bcustomer\s+data\b|\bcustomer\s+records?\b", "customer data"),
            (r"\bfinancial\s+(?:data|records?|information)\b|\bpayment\s+data\b", "financial data"),
            (r"\bregulated\s+data\b|\bsensitive\s+data\b", "sensitive/regulated data"),
        ),
    )
    if sensitive_hits:
        mitigation = _find_phrases(
            text,
            (
                (r"\bhuman\s+(?:in\s+the\s+loop|review|approval)\b", "human review"),
                (r"\bmitigation\b|\bsafeguards?\b|\bredact", "mitigation/safeguards"),
            ),
        )
        answer = "involves " + ", ".join(sensitive_hits)
        if mitigation:
            answer += f" (mitigation: {', '.join(mitigation)})"
        data["sensitive_or_regulated_data"] = answer

    high_impact = _find_phrases(
        text,
        (
            (r"\bcustomer[- ]facing\b|\bcustomers?\s+see\b|\bexternal\s+customer\b", "customer-facing"),
            (r"\bregulatory\s+fine\b|\bfines?\b|\bpenalt(?:y|ies)\b", "regulatory fine"),
            (r"\bsafety[- ]critical\b|\bphysical\s+harm\b|\bpatient\s+safety\b", "safety impact"),
            (r"\bfinancial\s+loss\b|\blost\s+revenue\b|\bmaterial\s+loss\b", "financial loss"),
        ),
    )
    low_impact = _find_phrases(
        text,
        (
            (r"\blow[- ]stakes?\b", "low-stakes"),
            (r"\binternal\s+only\b|\binternal\s+process\b|\bno\s+external\s+impact\b", "internal only"),
            (r"\bhuman\s+(?:in\s+the\s+loop|review|approval)\b", "human review"),
            (r"\beasily\s+reversible\b|\beasy\s+to\s+correct\b", "easily reversible"),
        ),
    )
    if high_impact or low_impact:
        parts: list[str] = []
        if high_impact:
            parts.append("higher impact: " + ", ".join(high_impact))
        if low_impact:
            parts.append("lower impact: " + ", ".join(low_impact))
        data["mistake_impact"] = "; ".join(parts)

    compliance_hits = _find_phrases(
        text,
        (
            (r"\bcompliance\b", "compliance"),
            (r"\baudit(?:ing|able|ors?)?\b", "audit"),
            (r"\blegal\s+(?:review|requirement|hold)\b|\blegal\b", "legal"),
            (r"\bregulatory\b|\bregulation\b", "regulatory"),
            (r"\bHIPAA\b|\bGDPR\b|\bSOX\b", "named regulation"),
        ),
    )
    data["compliance_legal_audit"] = _join_hits(
        compliance_hits, prefix="requirements"
    )

    change_hits = _find_phrases(
        text,
        (
            (r"\bchange\s+resistance\b|\bresist(?:s|ed|ing|ant|ance)?\b|\bpushback\b", "change resistance"),
            (r"\btraining\s+(?:needed|required|necessary)\b|\bneed(?:s)?\s+training\b", "training needed"),
            (r"\bsteep\s+learning\s+curve\b|\bnew\s+ways?\s+of\s+working\b", "new ways of working"),
            (r"\blow\s+change\b|\bminimal\s+change\b|\blittle\s+change\b", "minimal change"),
            (r"\busers?\s+(?:are\s+)?unprepared\b|\badoption\s+risk\b", "adoption risk"),
        ),
    )
    data["change_and_resistance"] = _join_hits(change_hits, prefix="change cues")

    # --- Readiness: owner / leadership / skills / timeline -----------------
    if re.search(
        r"leadership is supportive|executive support|leadership support|"
        r"executive sponsor|sponsored by leadership",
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
    else:
        named_owner = re.search(
            r"\b(?:owned by|executive sponsor(?:\s+is)?)\s+([A-Z][\w.\-]+(?:\s+[A-Z][\w.\-]+){0,3})",
            text,
        )
        if named_owner:
            data["owner_or_sponsor"] = named_owner.group(1).strip()

    skills_hits = _find_phrases(
        text,
        (
            (r"\blicenses?\s+(?:already\s+)?(?:in\s+place|available|owned)\b|\balready\s+have\s+(?:the\s+)?licenses?\b", "licenses in place"),
            (r"\balready\s+have\b(?:\s+the)?\s+(?:skills|tools|access)\b|\bskills?\s+(?:and\s+tools\s+)?(?:are\s+)?in\s+place\b", "skills/tools already have"),
            (r"\bneed(?:s)?\s+(?:to\s+)?(?:hire|training|train|purchase|buy)\b|\bhire\b|\bnew\s+training\b", "need training/hire"),
            (r"\bno\s+(?:Power\s+Platform|Copilot|AI)\s+licenses?\b|\blicenses?\s+required\b", "licenses required"),
            (r"\benvironments?\s+(?:ready|available)\b|\bdata\s+access\s+(?:ready|available)\b", "environment/access ready"),
        ),
    )
    data["skills_and_tools"] = _join_hits(skills_hits, prefix="skills/tools cues")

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
