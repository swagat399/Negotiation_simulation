"""
Application settings - loads .env, validates, and provides typed config.

Usage:
    from config.settings import get_settings
    settings = get_settings()
"""

from pydantic_settings import BaseSettings
from pydantic import Field
from typing import Optional


class TierDefaults:
    """Default simulation parameters per tier."""

    TIERS = {
        1: {"max_agents": 3, "default_rounds": 8, "sim_runs": 75},
        2: {"max_agents": 10, "default_rounds": 15, "sim_runs": 150},
        3: {"max_agents": 20, "default_rounds": 25, "sim_runs": 300},
        4: {"max_agents": 100, "default_rounds": 50, "sim_runs": 750},
    }

    @classmethod
    def get(cls, tier: int) -> dict:
        return cls.TIERS.get(tier, cls.TIERS[1])


class Settings(BaseSettings):
    """
    Main application settings.
    Loads from .env file, validates types, provides defaults.
    """

    # --- API Keys (from .env) ---
    groq_api_key: str = Field(..., description="Groq API key - required. Get free at console.groq.com")

    # Optional: add more providers later without breaking anything
    openai_api_key: Optional[str] = Field(default=None, description="OpenAI API key - optional fallback")
    anthropic_api_key: Optional[str] = Field(default=None, description="Anthropic API key - optional")

    # --- Model Configuration ---
    # Qwen3-32B: best reasoning on Groq. Used for extraction + reports.
    extraction_model: str = Field(
        default="groq/llama-3.3-70b-versatile",
        description="Model for conflict graph extraction (needs strong reasoning)",
    )
    # Llama 3.3 70B: fast, reliable role-play. Used for agent deliberation.
    agent_model: str = Field(
        default="groq/llama-3.3-70b-versatile",
        description="Model for agent deliberation (called frequently, needs good role-play)",
    )
    # Qwen3-32B: strong writing for final reports.
    report_model: str = Field(
        default="groq/llama-3.3-70b-versatile",
        description="Model for final report generation (needs strong writing)",
    )

    # --- LLM Parameters ---
    extraction_temperature: float = Field(
        default=0.2,
        ge=0.0,
        le=1.0,
        description="Low temp for structured extraction (we want consistency)",
    )
    agent_temperature: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Higher temp for agent behavior (we want variation)",
    )
    report_temperature: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Medium temp for report writing",
    )
    max_tokens_extraction: int = Field(default=4096)
    max_tokens_agent: int = Field(default=2048)
    max_tokens_report: int = Field(default=8192)

    # --- Simulation Defaults ---
    default_tier: int = Field(default=2, ge=1, le=4)
    max_simulation_runs: int = Field(
        default=500,
        description="Hard cap on sim runs to prevent cost explosion",
    )
    cost_cap_usd: float = Field(
        default=20.0,
        description="Max spend per simulation job in USD",
    )

    # --- Infrastructure (Phase 2+) ---
    redis_url: str = Field(default="redis://localhost:6379/0")
    database_url: Optional[str] = Field(default=None)

    # --- Logging ---
    log_level: str = Field(default="INFO")

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }

    def get_tier_config(self, tier: int) -> dict:
        """Get merged config: tier defaults + global overrides."""
        tier_defaults = TierDefaults.get(tier)
        return {
            **tier_defaults,
            "cost_cap_usd": self.cost_cap_usd,
            "max_simulation_runs": min(
                tier_defaults["sim_runs"], self.max_simulation_runs
            ),
        }


# Lazy singleton - only validates when you actually use it
_settings = None


def get_settings() -> Settings:
    """Get or create the settings singleton. Validates .env on first call."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings