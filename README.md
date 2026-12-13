# Use-Case Scorer

Streamlit app that turns a free-text AI/automation use-case description into a scored assessment of **Value**, **Feasibility**, **Risk**, and **Readiness**.

## What it does

1. You describe the use case in free text.
2. An LLM extracts answers to a fixed discovery questionnaire.
3. The app asks **only** the questions that are still missing.
4. You can answer follow-ups, edit extracted fields, or click **Score anyway** at any time.
5. You get category scores (1–5) with cited support, a weighted overall priority, and a short recommendation.

Always-visible note:

> The more complete the information you provide, the more accurate the score and the higher the chance the use case will succeed.

### Overall priority weights

| Category    | Weight |
|-------------|--------|
| Value       | 30%    |
| Feasibility | 25%    |
| Risk        | 25%    |
| Readiness   | 20%    |

## Project layout

```
use-case-scorer/
├── app.py           # Streamlit UI + session state
├── extractor.py     # Extraction + follow-up + merge
├── scorer.py        # LLM scoring (+ offline heuristic)
├── models.py        # Pydantic models and question catalog
├── prompts.py       # System/user prompts
├── llm.py           # OpenAI / Anthropic provider helpers
├── tests/           # Offline extractor/scorer + AppTest
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.11+
- An API key for **OpenAI** and/or **Anthropic** (unless you only use the offline heuristic scorer)

## Setup

```bash
cd use-case-scorer
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Environment variables / Streamlit secrets

API keys must come from the environment or Streamlit secrets — never hard-coded.

| Variable            | Required | Description |
|---------------------|----------|-------------|
| `OPENAI_API_KEY`    | one of   | OpenAI API key |
| `ANTHROPIC_API_KEY` | one of   | Anthropic API key |
| `LLM_PROVIDER`      | no       | `openai` or `anthropic` (auto-detected from which key is set) |
| `OPENAI_MODEL`      | no       | Default: `gpt-4o-mini` |
| `ANTHROPIC_MODEL`   | no       | Default: `claude-sonnet-4-20250514` |

### Shell example

```bash
export LLM_PROVIDER=openai
export OPENAI_API_KEY=sk-...
# or
export LLM_PROVIDER=anthropic
export ANTHROPIC_API_KEY=sk-ant-...
```

### Streamlit secrets example

Create `.streamlit/secrets.toml` (do not commit real keys):

```toml
LLM_PROVIDER = "openai"
OPENAI_API_KEY = "sk-..."
# OPENAI_MODEL = "gpt-4o-mini"

# Or Anthropic:
# LLM_PROVIDER = "anthropic"
# ANTHROPIC_API_KEY = "sk-ant-..."
# ANTHROPIC_MODEL = "claude-sonnet-4-20250514"
```

Optional: copy a local `.env` and load it yourself before launching Streamlit; the app also reads plain environment variables.

## Run

```bash
streamlit run app.py
```

Then open the URL Streamlit prints (usually `http://localhost:8501`).

### Offline mode (no API key)

In the sidebar, enable **Use offline heuristic scorer (no API)**. The UI shows a clear banner:

> Offline estimate: keyword-based, not AI. Add an API key for a full analysis.

**How it works**

1. **Keyword extraction** fills Value / Feasibility / Risk / Readiness fields when the text supports them — hours and headcount, frequency, named systems, outcomes, \$/savings/revenue, data quality (clean/messy/siloed/spreadsheets), process clarity (documented/ad hoc), sensitive/regulated data (PII, PHI, HIPAA, GDPR, SOX, confidential, customer/financial data), mistake impact, compliance/audit/legal, change resistance/training, skills/tools, owner, leadership, timeline.
2. **Quality-aware scoring** blends completeness (how many questions were answered) with signals in those answers (e.g. high hours × headcount raises Value; named blockers lower Feasibility; sensitive data without mitigation lowers the safer Risk score; owner + sponsor + urgency raise Readiness). Thin input still caps the score. Each category exposes a **confidence** = fraction of its questions answered; reasoning and citations name the phrases that drove the score.
3. **Recommendations**: sparse forms get **Needs more discovery**. **High risk – pause** is reserved for cases where risk fields actually show danger — not merely a thin form. Risk polarity remains **higher = safer**.
4. **Edit and re-score**: extracted answers are editable; offline mode calls this out so you can correct keyword misses before scoring again.

Full LLM extraction/follow-ups still need a real API key.

### Tests

```bash
python -m pytest tests/ -q
```

Covers offline extraction rules, quality-aware scoring / recommendation logic, and a Streamlit `AppTest` offline flow (describe → extract → score).

## Scoring output

Each category returns:

- integer score **1–5**
- short reasoning
- **cited support** from user input (or `not provided`)
- optional **confidence** (offline heuristic: share of category questions answered)

Plus:

- **overall priority** = weighted average of the four scores
- short **recommendation** (e.g. Proceed / Needs more discovery / High risk – pause)

## Notes

- Conversation and extracted answers live in `st.session_state`.
- Missing answers are allowed; incompleteness is shown and tends to lower confidence/accuracy of the score.
- Risk is scored so that **higher = safer / lower risk posture**.
