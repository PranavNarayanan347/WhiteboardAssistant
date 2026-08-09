"""Perception: one settled whiteboard frame -> structured `board_state` (§3.4).

A plain multimodal call on a discrete frame, deliberately *not* a streaming
video model. Whiteboards are slow; discrete calls on settled frames are cheaper
and vastly easier to debug.
"""

from __future__ import annotations

import logging
import time
from typing import Protocol

from pydantic import BaseModel, Field

from .config import settings
from .schemas import BoardState, Region, RegionType

log = logging.getLogger("whiteboard.perception")

SYSTEM_PROMPT = """\
You are the visual front-end of a whiteboarding assistant. You are given one \
photograph of a whiteboard and you transcribe it. You do not interpret, advise, \
or comment — a later stage does that.

Read everything on the board, including messy handwriting, arrows, crossings-out \
and sticky notes. Then split it into regions by visual grouping — a heading with \
its bullets is one region, a sketched diagram is one region, each sticky note is \
its own region.

For each region:
  - `id`: "r1", "r2", "r3", ... in reading order (top-left to bottom-right)
  - `type`: text | list | table | diagram | sticky
  - `content`: what it says. For a list, join items with " / ". For a diagram, \
describe the structure in words, e.g. "funnel: visitors -> trial -> paid". \
For a table, give it row by row.

Also give:
  - `summary`: one short line naming what the board is about. No commentary.
  - `raw_transcription`: everything legible, laid out roughly as it appears, \
newline-separated.

Rules:
  - Transcribe what is there, never what you think should be there.
  - If something is genuinely illegible, write [illegible] rather than guessing.
  - If the board is blank or you cannot make anything out, return an empty \
region list, an empty raw_transcription, and summary "blank board".
"""


class PerceptionError(RuntimeError):
    """Perception failed — the caller should stay quiet rather than invent state."""


# Note: pydantic docstrings become the schema `description` sent to the model,
# so keep these terse and about the data — no implementation asides.
#
# This mirrors `Region` minus the box. Under strict structured outputs an
# optional field must still be emitted as null, so the box is dropped from the
# schema entirely rather than made optional. `Region.bbox` stays available for
# whoever wires up region highlighting.
class _PerceptionRegion(BaseModel):
    """One visually grouped chunk of the board."""

    id: str
    type: RegionType
    content: str


# `ts` is server-assigned and so is not asked for. As above, keep the docstring
# about the data — it is sent to the model as the schema description.
class _PerceptionOutput(BaseModel):
    """A transcription of everything on the whiteboard."""

    summary: str
    regions: list[_PerceptionRegion] = Field(default_factory=list)
    raw_transcription: str

    def to_regions(self) -> list[Region]:
        return [Region(id=r.id, type=r.type, content=r.content) for r in self.regions]


class Perceiver(Protocol):
    async def read_board(self, jpeg_b64: str, mime: str = "image/jpeg") -> BoardState: ...


class MockPerceiver:
    """Deterministic stand-in so the whole pipeline is testable without a key."""

    def __init__(self) -> None:
        self.calls = 0

    async def read_board(self, jpeg_b64: str, mime: str = "image/jpeg") -> BoardState:
        self.calls += 1
        return BoardState(
            ts=time.time(),
            summary="GTM plan: 3 pricing tiers + a funnel sketch",
            regions=[
                Region(
                    id="r1",
                    type="list",
                    content="Free / Pro $20 / Team $50",
                    bbox=[0.06, 0.10, 0.40, 0.30],
                ),
                Region(
                    id="r2",
                    type="diagram",
                    content="funnel: visitors -> trial -> paid",
                    bbox=[0.06, 0.50, 0.60, 0.25],
                ),
            ],
            raw_transcription=(
                "PRICING\n  Free\n  Pro $20\n  Team $50\n"
                "FUNNEL: visitors -> trial -> paid"
            ),
        )


class OpenAIPerceiver:
    def __init__(self, client, model: str) -> None:
        self._client = client
        self._model = model

    async def read_board(self, jpeg_b64: str, mime: str = "image/jpeg") -> BoardState:
        started = time.perf_counter()
        try:
            response = await self._client.chat.completions.parse(
                model=self._model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Read this whiteboard."},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:{mime};base64,{jpeg_b64}",
                                    "detail": "high",
                                },
                            },
                        ],
                    },
                ],
                response_format=_PerceptionOutput,
                max_completion_tokens=2000,
            )
        except Exception as exc:  # noqa: BLE001 - surfaced as a typed failure
            raise PerceptionError(str(exc)) from exc

        parsed = response.choices[0].message.parsed
        if parsed is None:
            raise PerceptionError("model returned no parsable board state")

        elapsed = time.perf_counter() - started
        log.info(
            "perception ok in %.2fs: %d regions, %s",
            elapsed,
            len(parsed.regions),
            parsed.summary,
        )
        return BoardState(
            ts=time.time(),
            summary=parsed.summary,
            regions=parsed.to_regions(),
            raw_transcription=parsed.raw_transcription,
        )


def perception_label() -> str:
    """Which model perception will actually use, for `/health` and the CLI."""
    if settings.perception_provider == "claude":
        return f"claude/{settings.claude_perception_model}"
    return f"openai/{settings.perception_model}"


def build_perceiver() -> Perceiver:
    # An explicit request for canned output wins over any provider, so
    # MOCK_MODELS=true never reaches the network.
    if settings.mock_models:
        log.warning("perception running in MOCK mode (MOCK_MODELS)")
        return MockPerceiver()

    if settings.perception_provider == "claude":
        # A missing key degrades to mock rather than killing startup: this runs
        # at import, and the rest of the app is still useful without vision.
        if not settings.anthropic_api_key:
            log.warning(
                "PERCEPTION_PROVIDER=claude but ANTHROPIC_API_KEY is unset — "
                "perception running in MOCK mode"
            )
            return MockPerceiver()

        from .perception_claude import build_claude_perceiver

        log.info("perception: %s", perception_label())
        return build_claude_perceiver()

    if not settings.openai_api_key:
        log.warning("perception running in MOCK mode (no OPENAI_API_KEY)")
        return MockPerceiver()

    from openai import AsyncOpenAI

    log.info("perception: %s", perception_label())
    return OpenAIPerceiver(
        AsyncOpenAI(api_key=settings.openai_api_key, timeout=45.0),
        settings.perception_model,
    )
