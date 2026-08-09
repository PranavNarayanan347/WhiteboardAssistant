"""Speaking mode: ambient (interjects on its own) vs ask-only (speaks when asked).

The switch arrives on the same channel as the questions, so the risk that
matters is misreading a real question as a setting.
"""

from __future__ import annotations

import base64
import math
import struct

import pytest
from fastapi.testclient import TestClient

from app.asr import MockTranscriber
from app.insight import InsightEngine, InsightProposal, MockInsightModel
from app.main import app
from app.mode import Mode, ModeDecision, confirmation, looks_like_mode_command
from app.perception import MockPerceiver
from app.schemas import BoardState, Region
from app.session import Session, SessionStore

IMAGE = base64.b64encode(b"jpeg").decode()


def tone(seconds: float = 1.0, rate: int = 16_000) -> str:
    samples = [
        int(0.3 * 32767 * math.sin(2 * math.pi * 220 * i / rate))
        for i in range(int(seconds * rate))
    ]
    return base64.b64encode(struct.pack(f"<{len(samples)}h", *samples)).decode()


def board() -> BoardState:
    return BoardState(
        summary="GTM plan",
        regions=[Region(id="r1", type="list", content="Free / Pro", bbox=[0, 0, 1, 1])],
        raw_transcription="Free\nPro",
    )


# -- the free pre-filter ---------------------------------------------------


@pytest.mark.parametrize(
    "utterance",
    [
        "stop interrupting me",
        "only speak when I ask you",
        "be quiet unless I ask",
        "you can jump in whenever",
        "go ahead and interject",
        "switch to ambient mode",
        "stay quiet for a bit",
        "mute yourself",
    ],
)
def test_prefilter_catches_plausible_mode_commands(utterance: str) -> None:
    assert looks_like_mode_command(utterance)


@pytest.mark.parametrize(
    "utterance",
    [
        "what are we missing here",
        "read me the third column",
        "what should I ask the customer",
        "does the pricing make sense",
        "how many signups do we need",
        "summarise the funnel",
    ],
)
def test_prefilter_lets_ordinary_questions_through_free(utterance: str) -> None:
    """Real questions must never pay for the classifier call."""
    assert not looks_like_mode_command(utterance)


def test_confirmation_reflects_the_mode() -> None:
    assert "speak up" in confirmation(Mode(proactive=True))
    assert "stay quiet" in confirmation(Mode(proactive=False))
    assert Mode(proactive=True).name == "ambient"
    assert Mode(proactive=False).name == "ask-only"


# -- resolve_mode ----------------------------------------------------------


class CountingModel(MockInsightModel):
    def __init__(self, decision: ModeDecision | None = None) -> None:
        super().__init__()
        self.classify_calls = 0
        self.decision = decision

    async def classify_mode(self, utterance: str) -> ModeDecision:
        self.classify_calls += 1
        if self.decision is not None:
            return self.decision
        return await super().classify_mode(utterance)


async def test_a_plain_question_skips_the_classifier_entirely() -> None:
    model = CountingModel()
    decision = await InsightEngine(model).resolve_mode("what are we missing here")
    assert decision.is_mode_command is False
    assert model.classify_calls == 0, "an ordinary question paid for a model call"


async def test_a_likely_command_is_sent_to_the_classifier() -> None:
    model = CountingModel(ModeDecision(is_mode_command=True, enable_proactive=False))
    decision = await InsightEngine(model).resolve_mode("stop interrupting me")
    assert model.classify_calls == 1
    assert decision.is_mode_command
    assert decision.enable_proactive is False


async def test_the_classifier_can_overrule_the_prefilter() -> None:
    """The pre-filter is over-inclusive on purpose; the model is the decider."""
    model = CountingModel(ModeDecision(is_mode_command=False))
    decision = await InsightEngine(model).resolve_mode("is this mode of pricing normal")
    assert model.classify_calls == 1
    assert decision.is_mode_command is False


async def test_a_broken_classifier_answers_the_question_instead() -> None:
    class Broken(MockInsightModel):
        async def classify_mode(self, utterance: str) -> ModeDecision:
            raise RuntimeError("timeout")

    decision = await InsightEngine(Broken()).resolve_mode("stop interrupting me")
    assert decision.is_mode_command is False


# -- the gate --------------------------------------------------------------


async def test_ask_only_mode_suppresses_the_proactive_trigger() -> None:
    session = Session(session_id="s1", proactive_enabled=False)
    session.record_board(board())
    model = CountingModel()

    decision = await InsightEngine(model, cooldown_s=0).consider(session, now=1000)

    assert not decision.speak
    assert decision.reason == "ask-only mode"
    assert model.calls == 0, "ask-only mode should not pay for an insight call"


async def test_ambient_mode_still_speaks() -> None:
    session = Session(session_id="s1", proactive_enabled=True)
    session.record_board(board())
    decision = await InsightEngine(MockInsightModel(), cooldown_s=0).consider(session, now=1000)
    assert decision.speak


async def test_ask_only_still_answers_questions() -> None:
    """The whole point: it goes quiet, it does not go deaf."""
    session = Session(session_id="s1", proactive_enabled=False)
    session.record_board(board())
    engine = InsightEngine(MockInsightModel())
    fragments = [f async for f in engine.answer(session, "what are we missing")]
    assert "".join(fragments).strip()


# -- through the socket ----------------------------------------------------


#: The live connection binds its transcriber once, so tests mutate this
#: instance rather than swapping `app.state.transcriber` mid-session.
TRANSCRIBER = MockTranscriber()


def wired() -> TestClient:
    app.state.perceiver = MockPerceiver()
    app.state.insight_engine = InsightEngine(MockInsightModel(), cooldown_s=0)
    app.state.transcriber = TRANSCRIBER
    app.state.sessions = SessionStore()
    return TestClient(app)


def speak(ws, text: str) -> list[dict]:
    """Drive one full voice turn, returning every message it produced."""
    TRANSCRIBER.text = text
    ws.send_json({"type": "voice_start"})
    ws.receive_json()
    ws.send_json({"type": "voice_chunk", "audio": tone()})
    ws.send_json({"type": "voice_end"})
    seen = []
    for _ in range(20):
        msg = ws.receive_json()
        seen.append(msg)
        if msg["type"] == "answer" and msg["final"]:
            break
    return seen


def settle_a_board(ws) -> list[dict]:
    """Send a frame and read until the proactive gate has reported either way."""
    ws.send_json({"type": "frame", "image": IMAGE})
    seen: list[dict] = []
    for _ in range(12):
        msg = ws.receive_json()
        seen.append(msg)
        if msg["type"] == "insight" or (
            msg["type"] == "status" and msg["stage"] == "insight"
        ):
            return seen
    raise AssertionError(f"gate never reported; saw {[m['type'] for m in seen]}")


def test_mode_is_announced_on_connect() -> None:
    with wired().websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello", "session_id": "s_mode"})
        ready = ws.receive_json()
        assert ready["type"] == "ready"
        assert ready["proactive"] is True
        assert ready["mode_name"] == "ambient"


def test_a_resumed_session_keeps_its_mode() -> None:
    client = wired()
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello", "session_id": "s_resume"})
        ws.receive_json()
        ws.send_json({"type": "set_mode", "proactive": False})
        ws.receive_json()

    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello", "session_id": "s_resume"})
        assert ws.receive_json()["proactive"] is False


def test_speaking_a_mode_command_switches_and_confirms_aloud() -> None:
    with wired().websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello", "session_id": "s_switch"})
        ws.receive_json()

        seen = speak(ws, "stop interrupting me")

        mode = next(m for m in seen if m["type"] == "mode")
        assert mode["proactive"] is False
        assert mode["spoken"] is True

        spoken = "".join(m["text"] for m in seen if m["type"] == "answer")
        assert "stay quiet" in spoken

    assert app.state.sessions.get("s_switch").proactive_enabled is False


def test_after_going_quiet_a_settled_board_produces_no_card() -> None:
    with wired().websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello", "session_id": "s_quiet"})
        ws.receive_json()
        speak(ws, "only speak when I ask you")

        seen = settle_a_board(ws)

    assert any(m["type"] == "board_state" for m in seen), "it should still be watching"
    assert not any(m["type"] == "insight" for m in seen)
    gate = next(m for m in seen if m["type"] == "status" and m["stage"] == "insight")
    assert gate["detail"] == "ask-only mode"


def test_a_question_is_answered_not_mistaken_for_a_command() -> None:
    with wired().websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello", "session_id": "s_question"})
        ws.receive_json()

        seen = speak(ws, "what are we missing here")

    assert not any(m["type"] == "mode" for m in seen), "a question flipped the mode"
    assert "".join(m["text"] for m in seen if m["type"] == "answer").strip()
    assert app.state.sessions.get("s_question").proactive_enabled is True


def test_the_panel_toggle_flips_the_same_switch() -> None:
    with wired().websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello", "session_id": "s_panel"})
        ws.receive_json()

        ws.send_json({"type": "set_mode", "proactive": False})
        msg = ws.receive_json()
        assert msg["type"] == "mode"
        assert msg["proactive"] is False
        assert msg["spoken"] is False

        ws.send_json({"type": "set_mode", "proactive": True})
        assert ws.receive_json()["proactive"] is True

    assert app.state.sessions.get("s_panel").proactive_enabled is True


def test_switching_back_on_restores_interjections() -> None:
    with wired().websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello", "session_id": "s_back"})
        ws.receive_json()
        speak(ws, "be quiet unless I ask")
        speak(ws, "you can jump in whenever")
        seen = settle_a_board(ws)

    assert any(m["type"] == "insight" for m in seen)
