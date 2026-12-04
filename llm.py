"""LLM provider helpers (OpenAI and Anthropic). Secrets from env / Streamlit secrets only."""

from __future__ import annotations

import json
import os
from typing import Any, Type, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


def _streamlit_secret(name: str) -> str | None:
    try:
        import streamlit as st

        if hasattr(st, "secrets") and name in st.secrets:
            value = st.secrets[name]
            if value is None:
                return None
            return str(value)
    except Exception:
        return None
    return None


def get_secret(name: str, default: str | None = None) -> str | None:
    """Read a secret from environment, then Streamlit secrets."""
    env_val = os.environ.get(name)
    if env_val not in (None, ""):
        return env_val
    secret_val = _streamlit_secret(name)
    if secret_val not in (None, ""):
        return secret_val
    return default


def resolve_provider() -> str:
    """Return configured provider: openai | anthropic."""
    explicit = (get_secret("LLM_PROVIDER") or "").strip().lower()
    if explicit in {"openai", "anthropic"}:
        return explicit
    if get_secret("OPENAI_API_KEY"):
        return "openai"
    if get_secret("ANTHROPIC_API_KEY"):
        return "anthropic"
    return "openai"


def resolve_model(provider: str | None = None) -> str:
    provider = provider or resolve_provider()
    if provider == "anthropic":
        return get_secret("ANTHROPIC_MODEL") or "claude-sonnet-4-20250514"
    return get_secret("OPENAI_MODEL") or "gpt-4o-mini"


class LLMError(RuntimeError):
    """Raised when the LLM call fails or credentials are missing."""


def _strip_json_fence(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
        if cleaned.startswith("json"):
            cleaned = cleaned[4:].strip()
    return cleaned


def complete_json(
    *,
    system: str,
    user: str,
    schema: Type[T],
    provider: str | None = None,
) -> T:
    """Call the configured LLM and parse the response into *schema*."""
    provider = provider or resolve_provider()
    model = resolve_model(provider)

    if provider == "anthropic":
        raw = _complete_anthropic(system=system, user=user, model=model, schema=schema)
    elif provider == "openai":
        raw = _complete_openai(system=system, user=user, model=model, schema=schema)
    else:
        raise LLMError(f"Unsupported LLM_PROVIDER: {provider}")

    try:
        return schema.model_validate_json(_strip_json_fence(raw))
    except Exception:
        # Fall back to json.loads then validate for slightly messy payloads
        data = json.loads(_strip_json_fence(raw))
        return schema.model_validate(data)


def _schema_instruction(schema: Type[BaseModel]) -> str:
    return (
        "Respond with ONLY valid JSON matching this JSON Schema "
        "(no markdown fences, no commentary):\n"
        f"{json.dumps(schema.model_json_schema(), indent=2)}"
    )


def _complete_openai(
    *,
    system: str,
    user: str,
    model: str,
    schema: Type[BaseModel],
) -> str:
    api_key = get_secret("OPENAI_API_KEY")
    if not api_key:
        raise LLMError(
            "OPENAI_API_KEY is not set. Add it to the environment or Streamlit secrets."
        )
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise LLMError("openai package is not installed. Run: pip install openai") from exc

    client = OpenAI(api_key=api_key)
    # Prefer structured outputs when available; fall back to JSON mode + schema prompt.
    messages = [
        {"role": "system", "content": system + "\n\n" + _schema_instruction(schema)},
        {"role": "user", "content": user},
    ]
    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            response_format={"type": "json_object"},
            temperature=0.2,
        )
    except Exception as exc:
        raise LLMError(f"OpenAI request failed: {exc}") from exc

    content = response.choices[0].message.content
    if not content:
        raise LLMError("OpenAI returned an empty response.")
    return content


def _complete_anthropic(
    *,
    system: str,
    user: str,
    model: str,
    schema: Type[BaseModel],
) -> str:
    api_key = get_secret("ANTHROPIC_API_KEY")
    if not api_key:
        raise LLMError(
            "ANTHROPIC_API_KEY is not set. Add it to the environment or Streamlit secrets."
        )
    try:
        import anthropic
    except ImportError as exc:
        raise LLMError(
            "anthropic package is not installed. Run: pip install anthropic"
        ) from exc

    client = anthropic.Anthropic(api_key=api_key)
    try:
        response = client.messages.create(
            model=model,
            max_tokens=4096,
            temperature=0.2,
            system=system + "\n\n" + _schema_instruction(schema),
            messages=[{"role": "user", "content": user}],
        )
    except Exception as exc:
        raise LLMError(f"Anthropic request failed: {exc}") from exc

    parts: list[str] = []
    for block in response.content:
        text = getattr(block, "text", None)
        if text:
            parts.append(text)
    content = "".join(parts).strip()
    if not content:
        raise LLMError("Anthropic returned an empty response.")
    return content


def provider_status() -> dict[str, Any]:
    """Return a non-secret snapshot of provider configuration for the UI."""
    provider = resolve_provider()
    return {
        "provider": provider,
        "model": resolve_model(provider),
        "openai_key_set": bool(get_secret("OPENAI_API_KEY")),
        "anthropic_key_set": bool(get_secret("ANTHROPIC_API_KEY")),
    }
