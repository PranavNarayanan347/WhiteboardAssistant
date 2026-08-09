"""Step 6: push-to-talk -> ASR -> reactive answer, and it always answers."""

from __future__ import annotations

import base64
import math
import struct

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.asr import MockTranscriber, duration_s, pcm16_to_float32
from app.insight import InsightEngine, MockInsightModel
from app.main import app
from app.perception import MockPerceiver
from app.schemas import BoardState
from app.session import Session, SessionStore


def tone(seconds: float, freq: float = 220.0, rate: int = 16_000) -> bytes:
    """A little PCM16 so tests exercise real byte handling, not empty buffers."""
    samples = [
        int(0.3 * 32767 * math.sin(2 * math.pi * freq * i / rate))
        for i in range(int(seconds * rate))
    ]
    return struct.pack(f"<{len(samples)}h", *samples)


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


# -- audio plumbing --------------------------------------------------------


def test_pcm16_decodes_to_unit_float() -> None:
    audio = pcm16_to_float32(struct.pack("<3h", 0, 32767, -32768))
    assert audio.dtype == np.float32
    assert audio[0] == 0.0
    assert audio[1] == pytest.approx(1.0, abs=1e-4)
    assert audio[2] == pytest.approx(-1.0)


def test_torn_trailing_byte_does_not_corrupt_the_stream() -> None:
    clean = tone(0.05)
    assert len(pcm16_to_float32(clean + b"\x01")) == len(clean) // 2


def test_duration_matches_sample_rate() -> None:
    assert duration_s(tone(1.5)) == pytest.approx(1.5, abs=0.01)


async def test_transcriber_ignores_a_stray_tap() -> None:
    assert await MockTranscriber().transcribe(tone(0.05)) == ""
    assert await MockTranscriber().transcribe(tone(1.0)) != ""


# -- reactive engine -------------------------------------------------------


async def test_reactive_answer_is_never_gated() -> None:
    """No cooldown, no novelty check, no speak flag — they asked."""
    session = Session(session_id="s1")
    session.record_board(BoardState(summary="GTM plan", regions=[], raw_transcription="x"))
    # Deliberately hostile conditions for the *proactive* path:
    session.last_spoken_at = 1e9  # mid-cooldown

    engine = InsightEngine(MockInsightModel(), cooldown_s=999)
    fragments = [f async for f in engine.answer(session, "what are we missing")]

    assert fragments, "a voice query must always produce an answer"
    assert "what are we missing" in "".join(fragments)


async def test_answer_works_before_any_board_has_been_read() -> None:
    engine = InsightEngine(MockInsightModel())
    fragments = [f async for f in engine.answer(Session(session_id="s1"), "hello?")]
    assert "".join(fragments)


async def test_a_broken_answer_stream_still_says_something() -> None:
    class Broken:
        async def propose(self, board, memory): ...

        async def answer(self, query, board, memory):
            raise RuntimeError("connection reset")
            yield ""  # pragma: no cover - unreachable, makes this an async generator

    reply = "".join([f async for f in InsightEngine(Broken()).answer(Session(session_id="s"), "q")])
    assert "couldn't get an answer" in reply


# -- through the socket ----------------------------------------------------


def wired_client() -> TestClient:
    app.state.perceiver = MockPerceiver()
    app.state.insight_engine = InsightEngine(MockInsightModel(), cooldown_s=25)
    app.state.transcriber = MockTranscriber()
    app.state.sessions = SessionStore()
    return TestClient(app)


def read_until_answer(ws, limit: int = 30) -> list[dict]:
    """Everything the server sent up to and including the final answer.

    Tests assert over the collected set rather than a fixed sequence, so adding
    or reordering a status message doesn't break every voice test.
    """
    seen: list[dict] = []
    for _ in range(limit):
        msg = ws.receive_json()
        seen.append(msg)
        if msg["type"] == "answer" and msg["final"]:
            return seen
    raise AssertionError(f"no final answer; saw {[m.get('type') for m in seen]}")


def answer_text(seen: list[dict]) -> str:
    return "".join(m["text"] for m in seen if m["type"] == "answer" and not m["final"])


def final_transcript(seen: list[dict]) -> str:
    finals = [m["text"] for m in seen if m["type"] == "transcript" and m["final"]]
    assert finals, "no final transcript was sent"
    return finals[-1]


def drain_answer(ws) -> str:
    return answer_text(read_until_answer(ws))


def test_full_voice_turn() -> None:
    with wired_client().websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello", "session_id": "s_voice"})
        ws.receive_json()

        ws.send_json({"type": "voice_start", "sample_rate": 16000})
        assert ws.receive_json()["state"] == "listening"

        audio = tone(1.0)
        half = len(audio) // 2
        ws.send_json({"type": "voice_chunk", "audio": b64(audio[:half])})
        ws.send_json({"type": "voice_chunk", "audio": b64(audio[half:])})
        ws.send_json({"type": "voice_end"})

        seen = read_until_answer(ws)
        assert any(
            m["type"] == "status" and m["state"] == "transcribing" for m in seen
        )
        assert final_transcript(seen) == "what are we missing here"
        reply = answer_text(seen)
        assert reply.strip()

    session = app.state.sessions.get("s_voice")
    assert len(session.conversation) == 1
    assert session.conversation[0].query == "what are we missing here"
    assert session.conversation[0].answer == reply.strip()
    assert session.reactive_in_flight is False


def test_a_tap_with_no_speech_reports_rather_than_answering() -> None:
    with wired_client().websocket_connect("/ws") as ws:
        ws.send_json({"type": "voice_start"})
        ws.receive_json()
        ws.send_json({"type": "voice_chunk", "audio": b64(tone(0.05))})
        ws.send_json({"type": "voice_end"})

        assert ws.receive_json()["state"] == "transcribing"
        empty = ws.receive_json()
        assert empty["state"] == "empty"

        ws.send_json({"type": "ping"})
        assert ws.receive_json()["type"] == "pong"


def test_malformed_audio_chunk_does_not_kill_the_turn() -> None:
    with wired_client().websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello", "session_id": "s_bad_audio"})
        ws.receive_json()
        ws.send_json({"type": "voice_start"})
        ws.receive_json()

        ws.send_json({"type": "voice_chunk", "audio": "!!!not base64!!!"})
        ws.send_json({"type": "voice_chunk", "audio": b64(tone(1.0))})
        ws.send_json({"type": "voice_end"})

        seen = read_until_answer(ws)
        assert final_transcript(seen) == "what are we missing here"
        assert answer_text(seen).strip()


def test_asr_failure_is_reported_and_releases_the_turn() -> None:
    class Broken:
        async def transcribe(self, pcm16: bytes) -> str:
            raise RuntimeError("model missing")

    client = wired_client()
    app.state.transcriber = Broken()

    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello", "session_id": "s_asr_fail"})
        ws.receive_json()
        ws.send_json({"type": "voice_start"})
        ws.receive_json()
        ws.send_json({"type": "voice_chunk", "audio": b64(tone(1.0))})
        ws.send_json({"type": "voice_end"})

        assert ws.receive_json()["state"] == "transcribing"
        failed = ws.receive_json()
        assert failed["state"] == "failed"

    # The proactive side must not stay muted because a voice turn broke.
    assert app.state.sessions.get("s_asr_fail").reactive_in_flight is False


def test_a_second_utterance_reuses_a_clean_buffer() -> None:
    with wired_client().websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello", "session_id": "s_twice"})
        ws.receive_json()

        for _ in range(2):
            ws.send_json({"type": "voice_start"})
            ws.receive_json()  # listening
            ws.send_json({"type": "voice_chunk", "audio": b64(tone(1.0))})
            ws.send_json({"type": "voice_end"})
            assert answer_text(read_until_answer(ws)).strip()

    session = app.state.sessions.get("s_twice")
    assert len(session.conversation) == 2
    # A fresh buffer each time: the second turn isn't the first one repeated.
    assert session.conversation[1].query == "what are we missing here"
