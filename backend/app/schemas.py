"""Structured types that flow between stages (spec §4).

`BoardState` is the contract between perception and the insight engine, and the
reason those two stages stay separate: you can look at what the system *read*
independently of what it *thought*.
"""

from __future__ import annotations

import time
from typing import Literal

from pydantic import BaseModel, Field

RegionType = Literal["text", "list", "table", "diagram", "sticky"]
InsightCategory = Literal["gap", "contradiction", "question", "suggestion", "projection"]


class Region(BaseModel):
    """One visually grouped chunk of the board."""

    id: str
    type: RegionType
    content: str
    # Normalised [x, y, w, h] in 0..1. Approximate — vision models are far better
    # at reading a region than at placing it, so treat this as a hint for
    # highlighting, never as geometry to compute with.
    bbox: list[float]


class BoardState(BaseModel):
    """What the board says right now."""

    ts: float = Field(default_factory=time.time)
    summary: str
    regions: list[Region] = Field(default_factory=list)
    raw_transcription: str

    @property
    def is_blank(self) -> bool:
        return not self.regions and not self.raw_transcription.strip()

    def digest(self) -> str:
        """Compact text rendering, for feeding into the insight engine."""
        if self.is_blank:
            return "(blank board)"
        lines = [f"Summary: {self.summary}"]
        for region in self.regions:
            lines.append(f"[{region.id}] ({region.type}) {region.content}")
        return "\n".join(lines)


class Insight(BaseModel):
    """Proactive engine output (§4). Only `speak=True` ever reaches the client."""

    speak: bool
    category: InsightCategory
    text: str
    confidence: float = 0.0
    references: list[str] = Field(default_factory=list)
    ts: float = Field(default_factory=time.time)


class Answer(BaseModel):
    """Reactive engine output — always produced, never gated."""

    text: str
    references: list[str] = Field(default_factory=list)
    ts: float = Field(default_factory=time.time)
