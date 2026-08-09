"""Step 4: session memory stays bounded and produces usable prompt material."""

from __future__ import annotations

from app.schemas import BoardState, Insight
from app.session import (
    MAX_BOARD_HISTORY,
    MAX_INSIGHTS,
    MAX_TURNS,
    Session,
    SessionStore,
)


def board(summary: str) -> BoardState:
    return BoardState(summary=summary, regions=[], raw_transcription=summary)


def insight(text: str, ts: float = 100.0) -> Insight:
    return Insight(speak=True, category="gap", text=text, ts=ts)


# -- board history ---------------------------------------------------------


def test_board_is_none_before_anything_is_read() -> None:
    session = Session(session_id="s1")
    assert session.board is None
    assert session.previous_board is None


def test_latest_and_previous_board() -> None:
    session = Session(session_id="s1")
    session.record_board(board("first"))
    assert session.previous_board is None
    session.record_board(board("second"))
    assert session.board.summary == "second"
    assert session.previous_board.summary == "first"


def test_board_history_is_bounded() -> None:
    session = Session(session_id="s1")
    for i in range(MAX_BOARD_HISTORY + 20):
        session.record_board(board(f"b{i}"))
    assert len(session.boards) == MAX_BOARD_HISTORY
    assert session.board.summary == f"b{MAX_BOARD_HISTORY + 19}"


def test_insight_and_conversation_logs_are_bounded() -> None:
    session = Session(session_id="s1")
    for i in range(MAX_INSIGHTS + 10):
        session.record_insight(insight(f"i{i}"))
    for i in range(MAX_TURNS + 10):
        session.record_turn(f"q{i}", f"a{i}")
    assert len(session.insights) == MAX_INSIGHTS
    assert len(session.conversation) == MAX_TURNS


# -- cooldown bookkeeping --------------------------------------------------


def test_never_spoken_is_infinitely_long_ago() -> None:
    assert Session(session_id="s1").seconds_since_spoken(now=500.0) == float("inf")


def test_seconds_since_spoken_tracks_last_insight() -> None:
    session = Session(session_id="s1")
    session.record_insight(insight("first", ts=100.0))
    session.record_insight(insight("second", ts=140.0))
    assert session.seconds_since_spoken(now=150.0) == 10.0


# -- prompt material -------------------------------------------------------


def test_digest_says_so_when_nothing_raised_yet() -> None:
    assert "Nothing has been raised yet" in Session(session_id="s1").memory_digest()


def test_digest_carries_prior_board_insights_and_conversation() -> None:
    session = Session(session_id="s1")
    session.record_board(board("pricing only"))
    session.record_board(board("pricing plus funnel"))
    session.record_insight(insight("no step between trial and paid"))
    session.record_turn("what are we missing", "a conversion trigger")

    digest = session.memory_digest()
    assert "previously said: pricing only" in digest
    assert "do not repeat" in digest
    assert "no step between trial and paid" in digest
    assert "what are we missing" in digest
    # The *current* board is passed separately, so it shouldn't be duplicated here.
    assert "pricing plus funnel" not in digest


def test_insight_log_is_just_the_texts() -> None:
    session = Session(session_id="s1")
    session.record_insight(insight("one"))
    session.record_insight(insight("two"))
    assert session.insight_log() == ["one", "two"]


# -- store -----------------------------------------------------------------


def test_get_creates_once_and_then_returns_the_same_session() -> None:
    store = SessionStore()
    first = store.get("s_abc")
    first.record_board(board("kept"))
    assert store.get("s_abc") is first
    assert store.get("s_abc").board.summary == "kept"
    assert len(store) == 1


def test_prune_evicts_only_idle_sessions() -> None:
    store = SessionStore(ttl_s=100.0)
    fresh = store.get("fresh")
    stale = store.get("stale")
    stale.touch(now=0.0)
    fresh.touch(now=1000.0)

    assert store.prune(now=1000.0) == 1
    assert len(store) == 1
    assert store.get("fresh") is fresh


def test_drop_removes_a_session() -> None:
    store = SessionStore()
    store.get("s1")
    store.drop("s1")
    assert len(store) == 0


# -- wired into the socket -------------------------------------------------


def test_frames_accumulate_into_session_memory() -> None:
    import base64

    from fastapi.testclient import TestClient

    from app.main import app
    from app.perception import MockPerceiver

    app.state.perceiver = MockPerceiver()
    app.state.sessions = SessionStore()
    image = base64.b64encode(b"jpeg").decode()

    with TestClient(app).websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello", "session_id": "s_memtest"})
        ws.receive_json()
        for _ in range(3):
            ws.send_json({"type": "frame", "image": image})
            for _ in range(3):  # status, board_state, status
                ws.receive_json()

    session = app.state.sessions.get("s_memtest")
    assert len(session.boards) == 3
    assert session.board is not None
    assert session.previous_board is not None
