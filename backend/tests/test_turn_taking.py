"""Step 7: the two loops share one socket without blocking or talking over each other."""

from __future__ import annotations

import asyncio
import base64
import math
import struct

from fastapi.testclient import TestClient

from app.asr import MockTranscriber
from app.insight import InsightEngine, MockInsightModel
from app.main import app
from app.perception import MockPerceiver
from app.schemas import BoardState
from app.session import SessionStore

IMAGE = base64.b64encode(b"jpeg").decode()


def tone(seconds: float, rate: int = 16_000) -> str:
    samples = [
        int(0.3 * 32767 * math.sin(2 * math.pi * 220 * i / rate))
        for i in range(int(seconds * rate))
    ]
    return base64.b64encode(struct.pack(f"<{len(samples)}h", *samples)).decode()


class SlowPerceiver:
    """Stands in for a real vision call, which takes seconds."""

    def __init__(self, delay: float = 1.0) -> None:
        self.delay = delay
        self.calls = 0

    async def read_board(self, jpeg_b64: str, mime: str = "image/jpeg") -> BoardState:
        self.calls += 1
        await asyncio.sleep(self.delay)
        return BoardState(
            summary="GTM plan", regions=[], raw_transcription="PRICING\nFree\nPro"
        )


def wire(perceiver=None) -> TestClient:
    app.state.perceiver = perceiver or MockPerceiver()
    app.state.insight_engine = InsightEngine(MockInsightModel(), cooldown_s=25)
    app.state.transcriber = MockTranscriber()
    app.state.sessions = SessionStore()
    return TestClient(app)


def collect_until(ws, predicate, limit: int = 40) -> list[dict]:
    """Read messages until `predicate` matches one, returning everything seen."""
    seen: list[dict] = []
    for _ in range(limit):
        msg = ws.receive_json()
        seen.append(msg)
        if predicate(msg):
            return seen
    raise AssertionError(f"never matched; saw {[m.get('type') for m in seen]}")


def is_final_answer(msg: dict) -> bool:
    return msg["type"] == "answer" and msg["final"]


def test_a_voice_query_is_not_blocked_by_a_slow_vision_call() -> None:
    """The reactive path is latency-critical; perception must not sit in front of it."""
    slow = SlowPerceiver(delay=1.0)
    with wire(slow).websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello", "session_id": "s_concurrent"})
        ws.receive_json()

        ws.send_json({"type": "frame", "image": IMAGE})
        ws.send_json({"type": "voice_start"})
        ws.send_json({"type": "voice_chunk", "audio": tone(1.0)})
        ws.send_json({"type": "voice_end"})

        seen = collect_until(ws, is_final_answer)

    # The whole voice turn landed before the 1s vision call had even finished.
    assert not any(
        m["type"] == "status" and m["stage"] == "perception" and m["state"] == "ok"
        for m in seen
    ), "the voice turn waited for perception"
    assert any(m["type"] == "transcript" for m in seen)


def test_proactive_stays_quiet_while_a_voice_turn_is_open() -> None:
    with wire().websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello", "session_id": "s_turns"})
        ws.receive_json()

        # Open a voice turn and leave it open.
        ws.send_json({"type": "voice_start"})
        assert ws.receive_json()["state"] == "listening"

        # A board settles mid-question. It should be read, but not spoken about.
        ws.send_json({"type": "frame", "image": IMAGE})
        seen = collect_until(
            ws, lambda m: m["type"] == "status" and m["stage"] == "insight"
        )

    assert any(m["type"] == "board_state" for m in seen), "perception should still run"
    assert not any(m["type"] == "insight" for m in seen), "it talked over the user"
    gate = next(m for m in seen if m["type"] == "status" and m["stage"] == "insight")
    assert gate["detail"] == "reactive turn in flight"


def test_the_turn_is_released_so_proactive_resumes_afterwards() -> None:
    with wire().websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello", "session_id": "s_release"})
        ws.receive_json()

        ws.send_json({"type": "voice_start"})
        ws.receive_json()
        ws.send_json({"type": "voice_chunk", "audio": tone(1.0)})
        ws.send_json({"type": "voice_end"})
        collect_until(ws, is_final_answer)

        ws.send_json({"type": "frame", "image": IMAGE})
        seen = collect_until(ws, lambda m: m["type"] == "insight")

    assert any(m["type"] == "insight" for m in seen)
    assert app.state.sessions.get("s_release").reactive_in_flight is False


def gate_ran(msg: dict) -> bool:
    """The proactive trigger reported, either as a card or as a reason for silence."""
    return msg["type"] == "insight" or (
        msg["type"] == "status" and msg["stage"] == "insight"
    )


def test_bunched_frames_coalesce_instead_of_piling_up_vision_calls() -> None:
    """Four settles in a burst must not buy four vision calls..."""
    slow = SlowPerceiver(delay=0.4)
    with wire(slow).websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello", "session_id": "s_pileup"})
        ws.receive_json()

        for _ in range(4):
            ws.send_json({"type": "frame", "image": IMAGE})

        # Two pipeline runs: the first frame, then the coalesced newest one.
        seen = collect_until(ws, gate_ran)
        seen += collect_until(ws, gate_ran)

    assert slow.calls == 2, f"expected 2 vision calls (first + newest), made {slow.calls}"
    assert any(m["state"] == "queued" for m in seen if m["type"] == "status")


def test_a_queued_frame_is_still_read_not_dropped() -> None:
    """...but the newest board must not be silently lost either."""
    slow = SlowPerceiver(delay=0.3)
    with wire(slow).websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello", "session_id": "s_queued"})
        ws.receive_json()
        ws.send_json({"type": "frame", "image": IMAGE})
        ws.send_json({"type": "frame", "image": IMAGE})
        collect_until(ws, gate_ran)
        collect_until(ws, gate_ran)

    # Both the original and the queued frame made it into session memory.
    assert len(app.state.sessions.get("s_queued").boards) == 2
