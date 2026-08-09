"""WebSocket message contracts (spec §4).

Inbound messages are validated with pydantic so a malformed client can't take
the socket down. Outbound messages are plain dicts built by helpers -- they are
small, and keeping them as dicts avoids serialisation ceremony on the hot path.
"""

from __future__ import annotations

import time
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, Field, TypeAdapter, ValidationError

# --------------------------------------------------------------------------
# client -> server
# --------------------------------------------------------------------------


class Hello(BaseModel):
    type: Literal["hello"]
    session_id: str | None = None


class Frame(BaseModel):
    """A settled whiteboard frame that passed the client-side gate (§3.2)."""

    type: Literal["frame"]
    session_id: str | None = None
    ts: float = Field(default_factory=time.time)
    image: str  # base64 JPEG, no data: prefix
    manual: bool = False  # True when the user hit "capture now"


class VoiceStart(BaseModel):
    type: Literal["voice_start"]
    session_id: str | None = None
    ts: float = Field(default_factory=time.time)
    sample_rate: int = 16000


class VoiceChunk(BaseModel):
    type: Literal["voice_chunk"]
    session_id: str | None = None
    audio: str  # base64 PCM16


class VoiceEnd(BaseModel):
    type: Literal["voice_end"]
    session_id: str | None = None


class SetMode(BaseModel):
    """Panel toggle — the same switch the spoken command flips."""

    type: Literal["set_mode"]
    session_id: str | None = None
    proactive: bool


class Ping(BaseModel):
    type: Literal["ping"]


ClientMessage = Annotated[
    Union[Hello, Frame, VoiceStart, VoiceChunk, VoiceEnd, SetMode, Ping],
    Field(discriminator="type"),
]

_client_adapter: TypeAdapter[ClientMessage] = TypeAdapter(ClientMessage)


class ProtocolError(Exception):
    """Raised when an inbound frame doesn't match any known message type."""


def parse_client_message(raw: Any) -> ClientMessage:
    try:
        return _client_adapter.validate_python(raw)
    except ValidationError as exc:
        raise ProtocolError(_first_error(exc)) from exc


def _first_error(exc: ValidationError) -> str:
    err = exc.errors()[0]
    loc = ".".join(str(p) for p in err["loc"]) or "message"
    return f"{loc}: {err['msg']}"


# --------------------------------------------------------------------------
# server -> client
# --------------------------------------------------------------------------


def ready(session_id: str, proactive: bool = True) -> dict[str, Any]:
    """Handshake. Carries the session's current mode so the panel starts in sync."""
    return {
        "type": "ready",
        "session_id": session_id,
        "ts": time.time(),
        "proactive": proactive,
        "mode_name": "ambient" if proactive else "ask-only",
    }


def pong() -> dict[str, Any]:
    return {"type": "pong", "ts": time.time()}


def mode(proactive: bool, spoken: bool = False) -> dict[str, Any]:
    """Current speaking mode. `spoken` marks a change the user made by voice."""
    return {
        "type": "mode",
        "proactive": proactive,
        "name": "ambient" if proactive else "ask-only",
        "spoken": spoken,
    }


def transcript(text: str, final: bool) -> dict[str, Any]:
    """Echo what ASR heard, so misread jargon is visible rather than mysterious."""
    return {"type": "transcript", "final": final, "text": text}


def answer(text: str, final: bool, references: list[str] | None = None) -> dict[str, Any]:
    """Streamed reactive answer. `text` is the fragment; `final` closes the turn."""
    return {
        "type": "answer",
        "reply_to": "voice",
        "text": text,
        "references": references or [],
        "final": final,
    }


def insight(item: Any) -> dict[str, Any]:
    """Only ever called for `speak=True` — gated insights never reach the client."""
    return {"type": "insight", **item.model_dump()}


def board_state(state: Any) -> dict[str, Any]:
    """Push the freshly read board so the panel can show what it actually saw."""
    return {"type": "board_state", "board_state": state.model_dump()}


def status(stage: str, state: str, detail: str | None = None) -> dict[str, Any]:
    """Progress pings so the UI can show what the pipeline is doing."""
    msg: dict[str, Any] = {"type": "status", "stage": stage, "state": state}
    if detail:
        msg["detail"] = detail
    return msg


def error(message: str) -> dict[str, Any]:
    return {"type": "error", "message": message, "ts": time.time()}
