"""Step 3: a settled frame becomes structured board state."""

from __future__ import annotations

import base64
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.perception import (
    SYSTEM_PROMPT,
    MockPerceiver,
    OpenAIPerceiver,
    PerceptionError,
    _PerceptionOutput,
    _PerceptionRegion,
)
from app.schemas import BoardState, Region

PIXEL = base64.b64encode(b"fake-jpeg-bytes").decode()


class FakeCompletions:
    """Stands in for `client.chat.completions`, capturing the outbound request."""

    def __init__(self, parsed: object | None, raises: Exception | None = None) -> None:
        self.parsed = parsed
        self.raises = raises
        self.kwargs: dict = {}

    async def parse(self, **kwargs):
        self.kwargs = kwargs
        if self.raises:
            raise self.raises
        message = SimpleNamespace(parsed=self.parsed)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def fake_client(parsed: object | None, raises: Exception | None = None):
    completions = FakeCompletions(parsed, raises)
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return client, completions


# -- schema ----------------------------------------------------------------


def test_digest_lists_regions() -> None:
    board = BoardState(
        summary="pricing",
        regions=[Region(id="r1", type="list", content="Free / Pro", bbox=[0, 0, 1, 1])],
        raw_transcription="Free\nPro",
    )
    digest = board.digest()
    assert "Summary: pricing" in digest
    assert "[r1] (list) Free / Pro" in digest


def test_blank_board_digest() -> None:
    board = BoardState(summary="blank board", regions=[], raw_transcription="   ")
    assert board.is_blank
    assert board.digest() == "(blank board)"


# -- OpenAI perceiver ------------------------------------------------------


async def test_sends_image_as_data_url_with_system_prompt() -> None:
    parsed = _PerceptionOutput(
        summary="pricing tiers",
        regions=[_PerceptionRegion(id="r1", type="list", content="Free / Pro")],
        raw_transcription="Free\nPro",
    )
    client, completions = fake_client(parsed)

    board = await OpenAIPerceiver(client, "gpt-4o").read_board(PIXEL)

    assert completions.kwargs["model"] == "gpt-4o"
    system, user = completions.kwargs["messages"]
    assert system["content"] == SYSTEM_PROMPT
    image = next(part for part in user["content"] if part["type"] == "image_url")
    assert image["image_url"]["url"] == f"data:image/jpeg;base64,{PIXEL}"

    assert board.summary == "pricing tiers"
    assert board.regions[0].id == "r1"
    assert board.ts > 0
    # Boxes are no longer requested from the model.
    assert board.regions[0].bbox is None
    region_schema = _PerceptionOutput.model_json_schema()["$defs"]["_PerceptionRegion"]
    assert "bbox" not in region_schema["properties"]


def test_model_schema_carries_no_implementation_asides() -> None:
    """Docstrings become the schema `description` the model actually reads."""
    schema = str(_PerceptionOutput.model_json_schema())
    for leak in ("bbox", "server-assigned", "Model-facing"):
        assert leak not in schema, f"{leak!r} is being sent to the model"


async def test_api_failure_becomes_perception_error() -> None:
    client, _ = fake_client(None, raises=RuntimeError("502 upstream"))
    with pytest.raises(PerceptionError, match="502 upstream"):
        await OpenAIPerceiver(client, "gpt-4o").read_board(PIXEL)


async def test_unparsable_response_becomes_perception_error() -> None:
    client, _ = fake_client(None)
    with pytest.raises(PerceptionError, match="no parsable board state"):
        await OpenAIPerceiver(client, "gpt-4o").read_board(PIXEL)


async def test_mock_perceiver_is_usable_board_state() -> None:
    board = await MockPerceiver().read_board(PIXEL)
    assert not board.is_blank
    assert {r.type for r in board.regions} <= {"text", "list", "table", "diagram", "sticky"}


# -- through the socket ----------------------------------------------------


def test_frame_yields_board_state_over_the_socket() -> None:
    app.state.perceiver = MockPerceiver()
    with TestClient(app).websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello"})
        ws.receive_json()
        ws.send_json({"type": "frame", "image": PIXEL})

        assert ws.receive_json() == {"type": "status", "stage": "perception", "state": "running"}
        board_msg = ws.receive_json()
        assert board_msg["type"] == "board_state"
        assert board_msg["board_state"]["summary"]
        assert ws.receive_json()["state"] == "ok"


def test_perception_failure_is_reported_not_fatal() -> None:
    class Broken:
        async def read_board(self, jpeg_b64: str) -> BoardState:
            raise PerceptionError("glare")

    app.state.perceiver = Broken()
    with TestClient(app).websocket_connect("/ws") as ws:
        ws.send_json({"type": "frame", "image": PIXEL})
        assert ws.receive_json()["state"] == "running"
        failed = ws.receive_json()
        assert failed["state"] == "failed"
        assert failed["detail"] == "glare"

        # The session survives a bad frame.
        ws.send_json({"type": "ping"})
        assert ws.receive_json()["type"] == "pong"
