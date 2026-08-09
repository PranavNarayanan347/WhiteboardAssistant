"""Session state (spec §3.6): what the board says, and what has already been said.

In-process and deliberately small. Everything is bounded — a session can run for
hours, and the only things worth carrying forward are the current board, a short
trail of how it got there, and enough of the conversation to make follow-ups
make sense.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

from .schemas import BoardState, Insight

# How much history is worth keeping. Prior boards exist to show *movement*
# ("they just replaced the pricing column"), not to be an archive.
MAX_BOARD_HISTORY = 8
MAX_INSIGHTS = 40
MAX_TURNS = 6
# Sessions the browser never closed cleanly shouldn't leak forever.
SESSION_TTL_S = 60 * 60


@dataclass
class VoiceTurn:
    query: str
    answer: str
    ts: float = field(default_factory=time.time)


@dataclass
class Session:
    session_id: str
    created_at: float = field(default_factory=time.time)
    last_seen_at: float = field(default_factory=time.time)

    boards: deque[BoardState] = field(
        default_factory=lambda: deque(maxlen=MAX_BOARD_HISTORY)
    )
    insights: deque[Insight] = field(default_factory=lambda: deque(maxlen=MAX_INSIGHTS))
    conversation: deque[VoiceTurn] = field(default_factory=lambda: deque(maxlen=MAX_TURNS))

    #: Whether it may interject on its own. False = ask-only: it still watches,
    #: reads and remembers the board, it just never volunteers. Switched by
    #: voice or from the panel.
    proactive_enabled: bool = True

    #: When the system last surfaced a proactive card — drives the cooldown (§3.7).
    last_spoken_at: float | None = None
    #: True while a voice turn is in flight, so the proactive side stays quiet (§3.7).
    reactive_in_flight: bool = False

    # -- board ------------------------------------------------------------

    @property
    def board(self) -> BoardState | None:
        """The latest board state, or None if nothing has been read yet."""
        return self.boards[-1] if self.boards else None

    @property
    def previous_board(self) -> BoardState | None:
        return self.boards[-2] if len(self.boards) > 1 else None

    def record_board(self, board: BoardState) -> None:
        self.boards.append(board)
        self.touch()

    # -- what has already been said ---------------------------------------

    def record_insight(self, insight: Insight) -> None:
        self.insights.append(insight)
        self.last_spoken_at = insight.ts
        self.touch()

    def record_turn(self, query: str, answer: str) -> None:
        self.conversation.append(VoiceTurn(query=query, answer=answer))
        self.touch()

    def seconds_since_spoken(self, now: float | None = None) -> float:
        """How long since the last proactive card. Infinite if it hasn't spoken yet."""
        if self.last_spoken_at is None:
            return float("inf")
        return (now if now is not None else time.time()) - self.last_spoken_at

    # -- prompt material ---------------------------------------------------

    def insight_log(self) -> list[str]:
        """Everything already surfaced, so the engine doesn't repeat itself."""
        return [insight.text for insight in self.insights]

    def memory_digest(self) -> str:
        """Compact view of the session for the insight engine's context."""
        parts: list[str] = []

        previous = self.previous_board
        if previous is not None:
            parts.append(f"The board previously said: {previous.summary}")

        if self.insights:
            already = "\n".join(f"- {text}" for text in self.insight_log())
            parts.append(f"Points already raised (do not repeat these):\n{already}")
        else:
            parts.append("Nothing has been raised yet this session.")

        if self.conversation:
            spoken = "\n".join(
                f"- They asked: {turn.query}\n  You answered: {turn.answer}"
                for turn in self.conversation
            )
            parts.append(f"Recent spoken exchanges:\n{spoken}")

        return "\n\n".join(parts)

    def touch(self, now: float | None = None) -> None:
        self.last_seen_at = now if now is not None else time.time()


class SessionStore:
    """Keyed by `session_id`. A dict is genuinely enough for the MVP (§3.6)."""

    def __init__(self, ttl_s: float = SESSION_TTL_S) -> None:
        self._sessions: dict[str, Session] = {}
        self._ttl_s = ttl_s

    def get(self, session_id: str) -> Session:
        session = self._sessions.get(session_id)
        if session is None:
            session = Session(session_id=session_id)
            self._sessions[session_id] = session
        session.touch()
        return session

    def drop(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def prune(self, now: float | None = None) -> int:
        """Evict sessions idle past the TTL. Returns how many went."""
        cutoff = (now if now is not None else time.time()) - self._ttl_s
        stale = [sid for sid, s in self._sessions.items() if s.last_seen_at < cutoff]
        for sid in stale:
            del self._sessions[sid]
        return len(stale)

    def __len__(self) -> int:
        return len(self._sessions)
