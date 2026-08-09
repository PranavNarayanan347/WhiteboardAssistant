"""Claude implementation of the `Perceiver` protocol (spec §8 swap point).

Kept in its own module so `perception.py` stays a pure OpenAI implementation —
the two are selected by `PERCEPTION_PROVIDER` and never mixed.

Why this exists: handwriting is the §6 risk, and a second vendor is the cheapest
way to find out whether a bad read is the board or the model. Perception is the
only stage that moves; the insight engine and ASR are untouched, so a swap
changes one variable at a time.

Model choice is a real latency tradeoff here, measured in the README — the
default is deliberately not the largest model, because the ambient loop has a
2–4s budget (§5) and Opus spends roughly triple that.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from anthropic import AsyncAnthropic
from pydantic import ValidationError

from .config import settings
from .perception import SYSTEM_PROMPT, PerceptionError, _PerceptionOutput
from .schemas import BoardState

log = logging.getLogger("whiteboard.perception.claude")

#: Thinking is on by default on the `-5` models. Transcription is
#: latency-critical and not a reasoning task, so effort is dialled down rather
#: than left at `high`.
DEFAULT_EFFORT = "low"

MAX_TOKENS = 2000

#: Request parameters only some models accept. Support does not follow model
#: family — `claude-sonnet-5` takes `effort` but refuses `fallbacks` — so rather
#: than keep a capability table that rots every time a model ships, each is
#: dropped after the API rejects it once. See `_unsupported_param`.
OPTIONAL_PARAMS = ("effort", "fallbacks")

FALLBACK_BETA = "server-side-fallback-2026-07-01"


def _unsupported_param(exc: Exception) -> str | None:
    """The optional parameter this error is complaining about, if that's what it is.

    The API rejects one with a 400 naming it, in one of two phrasings:
    "'claude-sonnet-5' does not support the `fallbacks` parameter" or
    "This model does not support the effort parameter".
    """
    message = str(exc)
    if "not support" not in message:
        return None
    return next((param for param in OPTIONAL_PARAMS if param in message), None)


def _explain(exc: Exception, model: str) -> str:
    """Turn a raw SDK failure into something that points at the actual cause."""
    if isinstance(exc, ValidationError) or "Invalid JSON" in str(exc):
        # Small models break the structured-output contract intermittently
        # rather than erroring, which otherwise surfaces as a bare pydantic
        # traceback that reads like a bug in the schema.
        return f"{model} returned malformed structured output"
    return str(exc)


class ClaudePerceiver:
    def __init__(
        self, client: AsyncAnthropic, model: str, effort: str = DEFAULT_EFFORT
    ) -> None:
        self._client = client
        self._model = model
        self._effort = effort
        #: Learned once per process, the first time the model refuses one.
        self._unsupported: set[str] = set()

    def _request(self, image_b64: str, mime: str) -> dict[str, Any]:
        request: dict[str, Any] = {
            "model": self._model,
            "max_tokens": MAX_TOKENS,
            "system": SYSTEM_PROMPT,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": mime,
                                "data": image_b64,
                            },
                        },
                        {"type": "text", "text": "Read this whiteboard."},
                    ],
                }
            ],
            # Deprecated in favour of `output_config.format`, but it is what
            # populates `parsed_output` with a typed object — passing the schema
            # through `output_config` hands back unparsed text instead.
            "output_format": _PerceptionOutput,
        }
        if "effort" not in self._unsupported:
            request["output_config"] = {"effort": self._effort}
        if "fallbacks" not in self._unsupported:
            # Safety classifiers can decline a request outright; routing the
            # refusal to a fallback model keeps a settle event from being
            # silently lost. Costs nothing when nothing is refused.
            request["fallbacks"] = "default"
            request["betas"] = [FALLBACK_BETA]
        return request

    async def _call(self, image_b64: str, mime: str):
        """Call the model, retrying without whichever optional parameter it rejects."""
        while True:
            try:
                return await self._client.beta.messages.parse(**self._request(image_b64, mime))
            except Exception as exc:  # noqa: BLE001 - surfaced as a typed failure
                param = _unsupported_param(exc)
                if param is None or param in self._unsupported:
                    raise PerceptionError(_explain(exc, self._model)) from exc
                log.info("%s does not accept `%s`; retrying without it", self._model, param)
                self._unsupported.add(param)

    async def read_board(self, jpeg_b64: str, mime: str = "image/jpeg") -> BoardState:
        started = time.perf_counter()
        response = await self._call(jpeg_b64, mime)

        # A refusal is a successful HTTP 200 with empty/partial content, so it
        # has to be checked before reading the parsed output.
        if response.stop_reason == "refusal":
            detail = getattr(response, "stop_details", None)
            category = getattr(detail, "category", None)
            raise PerceptionError(f"model declined the image (category={category})")

        parsed = response.parsed_output
        if parsed is None:
            raise PerceptionError("model returned no parsable board state")

        log.info(
            "perception ok in %.2fs: %d regions, %s",
            time.perf_counter() - started,
            len(parsed.regions),
            parsed.summary,
        )
        return BoardState(
            ts=time.time(),
            summary=parsed.summary,
            regions=parsed.to_regions(),
            raw_transcription=parsed.raw_transcription,
        )


def build_claude_perceiver() -> ClaudePerceiver:
    return ClaudePerceiver(
        AsyncAnthropic(api_key=settings.anthropic_api_key, timeout=60.0),
        settings.claude_perception_model,
        settings.claude_perception_effort,
    )
