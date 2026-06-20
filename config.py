"""
Central configuration for the Market & Competitor Analysis Agent.

Every external credential is read from the environment (.env file) -- nothing
is ever hardcoded here. Copy .env.example to .env and fill in your own keys
before running the app.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


def _bool(env_key: str, default: bool = False) -> bool:
    val = os.getenv(env_key)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # --- LLM provider switch ---
    # "groq" (default) or "nebius". Both are OpenAI-compatible APIs, so
    # tools/llm_client.py just points the same ChatOpenAI client at whichever
    # one is selected -- nothing else in the codebase needs to know which
    # provider is active.
    #
    # Why this is a switch instead of a hard swap: the bootcamp brief
    # requires at least one model call through Nebius Token Factory for
    # cohort comparison. Keep LLM_PROVIDER=groq for day-to-day fast/cheap
    # iteration, flip to LLM_PROVIDER=nebius (no code changes needed) before
    # you submit if you need that requirement satisfied.
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "groq").strip().lower())


    # --- Groq (OpenAI-compatible) ---
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    groq_base_url: str = field(default_factory=lambda: os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"))
    groq_model: str = field(default_factory=lambda: os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"))
    groq_fast_model: str = field(default_factory=lambda: os.getenv("GROQ_FAST_MODEL", "llama-3.3-70b-versatile"))

    # --- Nebius Token Factory (OpenAI-compatible) ---
    nebius_api_key: str = field(default_factory=lambda: os.getenv("NEBIUS_API_KEY", ""))
    nebius_base_url: str = field(
        default_factory=lambda: os.getenv("NEBIUS_BASE_URL", "https://api.tokenfactory.nebius.com/v1/")
    )
    nebius_model: str = field(
        default_factory=lambda: os.getenv("NEBIUS_MODEL", "meta-llama/Meta-Llama-3.1-70B-Instruct")
    )
    nebius_fast_model: str = field(
        default_factory=lambda: os.getenv("NEBIUS_FAST_MODEL", "meta-llama/Meta-Llama-3.1-8B-Instruct-fast")
    )

    # --- Zerodha Kite Connect (optional, off by default) ---
    use_zerodha: bool = field(default_factory=lambda: _bool("USE_ZERODHA", False))
    kite_api_key: str = field(default_factory=lambda: os.getenv("KITE_API_KEY", ""))
    kite_api_secret: str = field(default_factory=lambda: os.getenv("KITE_API_SECRET", ""))
    kite_access_token: str = field(default_factory=lambda: os.getenv("KITE_ACCESS_TOKEN", ""))

    # --- News ---
    use_newsapi_fallback: bool = field(default_factory=lambda: _bool("USE_NEWSAPI_FALLBACK", False))
    newsapi_key: str = field(default_factory=lambda: os.getenv("NEWSAPI_KEY", ""))

    # --- App behavior ---
    default_num_competitors: int = field(
        default_factory=lambda: int(os.getenv("DEFAULT_NUM_COMPETITORS", "4"))
    )
    cache_ttl_seconds: int = field(default_factory=lambda: int(os.getenv("CACHE_TTL_SECONDS", "900")))


settings = Settings()


def active_llm_api_key() -> str:
    return settings.groq_api_key if settings.llm_provider == "groq" else settings.nebius_api_key


def active_llm_key_env_var() -> str:
    return "GROQ_API_KEY" if settings.llm_provider == "groq" else "NEBIUS_API_KEY"


def llm_is_configured() -> bool:
    return bool(active_llm_api_key())
