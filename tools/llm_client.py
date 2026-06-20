"""
Thin wrapper around an OpenAI-compatible Chat Completions API. Provider is
switchable via LLM_PROVIDER in .env -- "groq" (default) or "nebius" -- see
config.py for why both exist. All agent "reasoning" calls (SWOT, pros/cons,
sentiment, forecast commentary, report synthesis) go through here.

Why a wrapper instead of calling langchain_openai.ChatOpenAI directly in every
agent?
  - One place to swap provider / model / base_url / retry policy.
  - One place to enforce "return JSON only" parsing with a safe fallback.
  - One place to guarantee LLM failures degrade gracefully instead of
    crashing a LangGraph node (a raised exception inside a node aborts the
    whole graph run, which would defeat every "errors.append(...) and
    continue" pattern used throughout agents/*).
  - Keeps agents framework-agnostic so they're easy to unit test.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any

from langchain_openai import ChatOpenAI
from tenacity import retry, retry_if_not_exception_type, stop_after_attempt, wait_exponential

from config import settings

logger = logging.getLogger(__name__)


class LLMNotConfigured(RuntimeError):
    """Raised when the active provider's API key is missing. Never retried (it won't fix itself)."""


def _client(model: str | None = None, temperature: float = 0.3) -> ChatOpenAI:
    provider = settings.llm_provider

    if provider == "groq":
        if not settings.groq_api_key:
            raise LLMNotConfigured(
                "GROQ_API_KEY is not set. Copy .env.example to .env and add your "
                "Groq API key (https://console.groq.com/keys)."
            )
        return ChatOpenAI(
            base_url=settings.groq_base_url,
            api_key=settings.groq_api_key,
            model=model or settings.groq_model,
            temperature=temperature,
        )

    if provider == "nebius":
        if not settings.nebius_api_key:
            raise LLMNotConfigured(
                "NEBIUS_API_KEY is not set. Copy .env.example to .env and add your "
                "Nebius Token Factory API key (https://tokenfactory.nebius.com)."
            )
        return ChatOpenAI(
            base_url=settings.nebius_base_url,
            api_key=settings.nebius_api_key,
            model=model or settings.nebius_model,
            temperature=temperature,
        )

    raise LLMNotConfigured(
        f"Unknown LLM_PROVIDER '{provider}' in .env -- expected 'groq' or 'nebius'."
    )


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_not_exception_type(LLMNotConfigured),  # config errors won't fix themselves on retry
    reraise=True,
)
def chat(prompt: str, system: str = "", *, model: str | None = None, temperature: float = 0.3) -> str:
    """Single-turn chat completion. Retries transient failures up to 3x, raises on hard failure."""
    llm = _client(model=model, temperature=temperature)
    messages = []
    if system:
        messages.append(("system", system))
    messages.append(("user", prompt))
    response = llm.invoke(messages)
    return (response.content or "").strip()


def chat_safe(prompt: str, system: str = "", *, model: str | None = None, temperature: float = 0.3, fallback: str = "") -> tuple[str, bool]:
    """
    Same as chat(), but never raises. Returns (text, ok). On any failure
    (missing key, network error, API error, exhausted retries), logs a
    warning and returns (fallback, False) so callers can surface a clear
    message in the UI instead of crashing the pipeline.
    """
    try:
        return chat(prompt, system=system, model=model, temperature=temperature), True
    except Exception as exc:  # noqa: BLE001 -- intentional boundary, see module docstring
        logger.warning("LLM chat() call failed: %s", exc)
        return fallback, False


def chat_json(prompt: str, system: str = "", *, model: str | None = None, temperature: float = 0.2) -> dict[str, Any]:
    """
    Chat completion that expects (and parses) a JSON object back.
    Falls back to extracting the first {...} block if the model wraps it in
    prose or markdown fences, and never raises -- returns {} on hard failure
    (missing key, network/API error, or unparseable response) so a single
    bad LLM call can't crash the pipeline.
    """
    json_system = (
        (system + "\n\n" if system else "")
        + "Respond with ONLY a single valid JSON object. No markdown fences, "
        "no commentary before or after."
    )
    raw, ok = chat_safe(prompt, system=json_system, model=model, temperature=temperature)
    if not ok or not raw:
        return {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
    return {}
