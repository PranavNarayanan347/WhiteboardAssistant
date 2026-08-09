"""The Claude perception provider (§8 swap point).

The interesting behaviour here is parameter negotiation: `effort` and
`fallbacks` are accepted by some models and rejected outright by others, so the
perceiver has to discover that at runtime instead of failing the read.
"""

from __future__ import annotations

import base64
from dataclasses import replace
from types import SimpleNamespace

import pytest

from app.perception import MockPerceiver, PerceptionError, _PerceptionOutput, _PerceptionRegion
from app.perception_claude import (
    FALLBACK_BETA,
    ClaudePerceiver,
    _unsupported_param,
)

PIXEL = base64.b64encode(b"fake-jpeg-bytes").decode()


def board_output() -> _PerceptionOutput:
    return _PerceptionOutput(
        summary="pricing tiers",
        regions=[_PerceptionRegion(id="r1", type="list", content="Free / Pro")],
        raw_transcription="Free\nPro",
    )


class FakeMessages:
    """Stands in for `client.beta.messages`, recording every attempt.

    `rejects` names parameters this fake model refuses, mimicking the 400 the
    real API returns.
    """

    def __init__(
        self,
        parsed: object | None = None,
        rejects: tuple[str, ...] = (),
        raises: Exception | None = None,
        stop_reason: str = "end_turn",
        stop_details: object | None = None,
    ) -> None:
        self.parsed = parsed
        self.rejects = rejects
        self.raises = raises
        self.stop_reason = stop_reason
        self.stop_details = stop_details
        self.attempts: list[dict] = []

    async def parse(self, **kwargs):
        self.attempts.append(kwargs)
        if self.raises:
            raise self.raises
        for param in self.rejects:
            if param == "effort" and "output_config" in kwargs:
                raise RuntimeError("This model does not support the effort parameter.")
            if param == "fallbacks" and "fallbacks" in kwargs:
                raise RuntimeError("'m' does not support the `fallbacks` parameter.")
        return SimpleNamespace(
            parsed_output=self.parsed,
            stop_reason=self.stop_reason,
            stop_details=self.stop_details,
        )


def fake_client(**kwargs):
    messages = FakeMessages(**kwargs)
    client = SimpleNamespace(beta=SimpleNamespace(messages=messages))
    return client, messages


def perceiver(client, model: str = "claude-opus-5") -> ClaudePerceiver:
    return ClaudePerceiver(client, model, "low")


# -- the happy path --------------------------------------------------------


async def test_sends_image_and_system_prompt_and_returns_board_state() -> None:
    client, messages = fake_client(parsed=board_output())

    board = await perceiver(client).read_board(PIXEL, "image/png")

    (attempt,) = messages.attempts
    assert attempt["model"] == "claude-opus-5"
    assert attempt["output_config"] == {"effort": "low"}
    assert attempt["fallbacks"] == "default"
    assert attempt["betas"] == [FALLBACK_BETA]

    content = attempt["messages"][0]["content"]
    image = next(part for part in content if part["type"] == "image")
    assert image["source"] == {"type": "base64", "media_type": "image/png", "data": PIXEL}

    assert board.summary == "pricing tiers"
    assert board.regions[0].id == "r1"
    # Boxes aren't requested from either provider.
    assert board.regions[0].bbox is None
    assert board.ts > 0


# -- parameter negotiation -------------------------------------------------


def test_recognises_both_phrasings_of_the_rejection() -> None:
    assert _unsupported_param(RuntimeError("does not support the `fallbacks` parameter")) == "fallbacks"
    assert _unsupported_param(RuntimeError("This model does not support the effort parameter")) == "effort"
    assert _unsupported_param(RuntimeError("529 overloaded")) is None


async def test_drops_a_rejected_parameter_and_retries() -> None:
    """claude-sonnet-5 takes `effort` but refuses `fallbacks`."""
    client, messages = fake_client(parsed=board_output(), rejects=("fallbacks",))

    board = await perceiver(client, "claude-sonnet-5").read_board(PIXEL)

    assert board.summary == "pricing tiers"
    first, second = messages.attempts
    assert "fallbacks" in first
    assert "fallbacks" not in second and "betas" not in second
    # The parameter it does accept survives the retry.
    assert second["output_config"] == {"effort": "low"}


async def test_drops_every_rejected_parameter() -> None:
    """Older models take neither, so both have to go before the read succeeds."""
    client, messages = fake_client(parsed=board_output(), rejects=("effort", "fallbacks"))

    board = await perceiver(client, "claude-haiku-4-5").read_board(PIXEL)

    assert board.summary == "pricing tiers"
    final = messages.attempts[-1]
    assert "output_config" not in final
    assert "fallbacks" not in final


async def test_negotiation_is_remembered_across_reads() -> None:
    """The cost of discovering support is paid once, not on every settle event."""
    client, messages = fake_client(parsed=board_output(), rejects=("effort", "fallbacks"))
    subject = perceiver(client, "claude-haiku-4-5")

    await subject.read_board(PIXEL)
    attempts_after_first = len(messages.attempts)
    await subject.read_board(PIXEL)

    assert len(messages.attempts) == attempts_after_first + 1


# -- failures --------------------------------------------------------------


async def test_api_failure_becomes_perception_error() -> None:
    client, _ = fake_client(raises=RuntimeError("502 upstream"))
    with pytest.raises(PerceptionError, match="502 upstream"):
        await perceiver(client).read_board(PIXEL)


async def test_a_refusal_is_not_read_as_an_empty_board() -> None:
    """A declined image returns HTTP 200, so it has to be caught explicitly."""
    client, _ = fake_client(
        parsed=None,
        stop_reason="refusal",
        stop_details=SimpleNamespace(category="image_safety"),
    )
    with pytest.raises(PerceptionError, match="image_safety"):
        await perceiver(client).read_board(PIXEL)


async def test_unparsable_response_becomes_perception_error() -> None:
    client, _ = fake_client(parsed=None)
    with pytest.raises(PerceptionError, match="no parsable board state"):
        await perceiver(client).read_board(PIXEL)


async def test_malformed_structured_output_names_the_model() -> None:
    """Small models truncate the JSON intermittently; the raw pydantic error
    reads like a schema bug, so it's reported as the model's failure instead."""
    client, _ = fake_client(
        raises=RuntimeError("1 validation error for _PerceptionOutput\n  Invalid JSON: EOF")
    )
    with pytest.raises(PerceptionError, match="claude-haiku-4-5 returned malformed"):
        await perceiver(client, "claude-haiku-4-5").read_board(PIXEL)


# -- provider selection ----------------------------------------------------


def configure(monkeypatch: pytest.MonkeyPatch, **overrides) -> None:
    """`Settings` is frozen, so swap in a replaced copy rather than mutating it."""
    from app import perception

    monkeypatch.setattr(perception, "settings", replace(perception.settings, **overrides))


def test_mock_models_wins_over_the_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    """MOCK_MODELS=true must never reach the network, whichever provider is set."""
    from app import perception

    configure(
        monkeypatch,
        mock_models=True,
        perception_provider="claude",
        anthropic_api_key="sk-real",
    )
    assert isinstance(perception.build_perceiver(), MockPerceiver)


def test_claude_without_a_key_degrades_instead_of_killing_startup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app import perception

    configure(
        monkeypatch,
        mock_models=False,
        perception_provider="claude",
        anthropic_api_key=None,
    )
    assert isinstance(perception.build_perceiver(), MockPerceiver)


def test_label_names_the_provider_actually_in_use(monkeypatch: pytest.MonkeyPatch) -> None:
    from app import perception

    configure(
        monkeypatch,
        perception_provider="claude",
        claude_perception_model="claude-haiku-4-5",
    )
    assert perception.perception_label() == "claude/claude-haiku-4-5"

    configure(monkeypatch, perception_provider="openai", perception_model="gpt-4o")
    assert perception.perception_label() == "openai/gpt-4o"
