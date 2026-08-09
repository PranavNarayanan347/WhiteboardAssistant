"""Runtime configuration, read from the environment (or a .env file at repo root)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(REPO_ROOT / ".env")


def _flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw) if raw else default


@dataclass(frozen=True)
class Settings:
    host: str = field(default_factory=lambda: os.getenv("HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: int(os.getenv("PORT", "8000")))

    openai_api_key: str | None = field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY") or None
    )
    # Multimodal model for perception (§3.4) and a cheaper text model for the
    # insight engine (§3.7). Both are swap points -- override in .env.
    perception_model: str = field(
        default_factory=lambda: os.getenv("PERCEPTION_MODEL", "gpt-4o")
    )
    insight_model: str = field(
        default_factory=lambda: os.getenv("INSIGHT_MODEL", "gpt-4o-mini")
    )

    # Perception alone is swappable to another vendor (§8): "openai" or
    # "claude". The insight engine and ASR are unaffected either way.
    perception_provider: str = field(
        default_factory=lambda: os.getenv("PERCEPTION_PROVIDER", "openai").strip().lower()
    )
    anthropic_api_key: str | None = field(
        default_factory=lambda: os.getenv("ANTHROPIC_API_KEY") or None
    )
    claude_perception_model: str = field(
        default_factory=lambda: os.getenv("CLAUDE_PERCEPTION_MODEL", "claude-sonnet-5")
    )
    # Only the `-5` generation accepts this; it is dropped for models that
    # reject it, so it is safe to leave set.
    claude_perception_effort: str = field(
        default_factory=lambda: os.getenv("CLAUDE_PERCEPTION_EFFORT", "low")
    )

    # When true (or when no API key is present) perception/insight return
    # deterministic canned output so the pipeline is testable without a key.
    mock_models: bool = field(default_factory=lambda: _flag("MOCK_MODELS", False))

    # Local ASR (§3.5). base.en keeps the reactive turn snappy on CPU; move to
    # small.en if it mangles product names, at roughly 2-3x the decode time.
    whisper_model: str = field(
        default_factory=lambda: os.getenv("WHISPER_MODEL", "base.en")
    )
    whisper_compute_type: str = field(
        default_factory=lambda: os.getenv("WHISPER_COMPUTE_TYPE", "int8")
    )
    mock_asr: bool = field(default_factory=lambda: _flag("MOCK_ASR", False))

    # Proactive speak gate (§3.7)
    insight_cooldown_s: float = field(
        default_factory=lambda: _float("INSIGHT_COOLDOWN_S", 25.0)
    )

    @property
    def use_mock(self) -> bool:
        return self.mock_models or not self.openai_api_key


settings = Settings()
