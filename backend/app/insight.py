"""The insight engine (spec §3.7) — where the product lives.

The proactive trigger's job is mostly *not* to speak. Three independent gates
stand between a settled board and a card reaching the user:

  1. a hard cooldown, checked before any model call (so silence is also cheap);
  2. the model's own `speak` decision, under a silence-by-default prompt;
  3. a novelty check against everything already surfaced this session.

Over-interruption is how this product dies, so each gate can veto alone.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Protocol

from pydantic import BaseModel, Field

from .config import settings
from .mode import CLASSIFIER_PROMPT, ModeDecision, looks_like_mode_command
from .schemas import BoardState, Insight, InsightCategory
from .session import Session

log = logging.getLogger("whiteboard.insight")

#: Above this similarity to something already said, an insight is a repeat.
NOVELTY_THRESHOLD = 0.6

SYSTEM_PROMPT = """\
You are a second pair of eyes on a whiteboard during a founder's working \
session. You watch quietly. Almost always, the right move is to say nothing.

You are shown the board as it now stands, plus what you have already raised. \
Decide whether you have something genuinely worth interrupting for.

Speak ONLY if you have one of:
  - gap: something load-bearing is missing from the thinking on the board
  - contradiction: two things on the board can't both be true
  - question: a specific, non-obvious question that would change their next move
  - suggestion: a concrete option they visibly haven't considered

Do NOT speak to:
  - describe, narrate, summarise or transcribe what is on the board — they can \
see it, and this is worthless
  - praise, encourage, or comment on how the session is going
  - restate or lightly reword anything in the already-raised list
  - ask something they have plainly already answered on the board
  - fill silence. Silence is the correct default and costs you nothing.

If you do speak: one sentence, under 25 words, specific to what is actually \
written. Reference the region ids it comes from. Prefer the sharp, concrete \
observation over the general one.

If you have nothing that clears that bar, set speak=false and leave text empty. \
This is the expected outcome most of the time.\
"""


ANSWER_SYSTEM_PROMPT = """\
You are a second pair of eyes on a whiteboard, and the person working at it has \
just asked you something out loud. Answer them.

You are given the board as it currently stands and the recent conversation. \
Ground your answer in what is actually written — cite what you're looking at \
rather than speaking generally. If they ask you to read something back, read it \
back exactly.

You are being spoken aloud, so: two or three sentences at most, plain \
conversational language, no lists, no markdown, no preamble. Don't restate the \
question. If the board genuinely doesn't contain what they're asking about, say \
so plainly in one sentence rather than guessing.\
"""


class InsightProposal(BaseModel):
    """What the model returns before the gates get a say."""

    speak: bool
    category: InsightCategory = "question"
    text: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    references: list[str] = Field(default_factory=list)


@dataclass
class GateDecision:
    """The outcome of one proactive trigger, including *why* it stayed quiet."""

    speak: bool
    reason: str
    insight: Insight | None = None


# --------------------------------------------------------------------------
# novelty (pure)
# --------------------------------------------------------------------------

_WORD = re.compile(r"[a-z0-9']+")


def _tokens(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


def similarity(a: str, b: str) -> float:
    """0..1 overlap between two insights.

    Combines word-set overlap (catches reordering) with sequence matching
    (catches light rewording); either one alone misses obvious repeats.
    """
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    jaccard = len(ta & tb) / len(ta | tb)
    ratio = SequenceMatcher(None, a.lower(), b.lower()).ratio()
    return max(jaccard, ratio)


def is_novel(text: str, already_said: list[str], threshold: float = NOVELTY_THRESHOLD) -> bool:
    return all(similarity(text, prior) < threshold for prior in already_said)


# --------------------------------------------------------------------------
# model layer
# --------------------------------------------------------------------------


class InsightModel(Protocol):
    async def propose(self, board: BoardState, memory: str) -> InsightProposal: ...

    def answer(self, query: str, board: BoardState | None, memory: str) -> AsyncIterator[str]:
        """Yield the spoken answer in fragments, for streaming straight into TTS."""
        ...

    async def classify_mode(self, utterance: str) -> ModeDecision:
        """Is this an instruction about when to speak, or a question?"""
        ...


class MockInsightModel:
    """Speaks once about the funnel, then goes quiet — enough to exercise the gates."""

    def __init__(self) -> None:
        self.calls = 0

    async def propose(self, board: BoardState, memory: str) -> InsightProposal:
        self.calls += 1
        if self.calls == 1:
            return InsightProposal(
                speak=True,
                category="gap",
                text=(
                    "The funnel has no step between trial and paid — "
                    "what's the conversion trigger?"
                ),
                confidence=0.7,
                references=[r.id for r in board.regions[:2]],
            )
        return InsightProposal(speak=False)

    async def answer(
        self, query: str, board: BoardState | None, memory: str
    ) -> AsyncIterator[str]:
        summary = board.summary if board else "nothing yet"
        for fragment in (
            f"You asked: {query}. ",
            f"Looking at the board — {summary} — ",
            "there's nothing forcing the jump from trial to paid.",
        ):
            yield fragment

    async def classify_mode(self, utterance: str) -> ModeDecision:
        """Keyword-only stand-in; the real one asks a model."""
        lowered = utterance.lower()
        quiet = any(
            phrase in lowered
            for phrase in (
                "quiet",
                "stop",
                "don't",
                "dont",
                "when i ask",
                "unless i ask",
                "silent",
                "silence",
                "mute",
                "shut up",
                "leave me",
                "say nothing",
            )
        )
        return ModeDecision(is_mode_command=True, enable_proactive=not quiet)


class OpenAIInsightModel:
    def __init__(self, client, model: str) -> None:
        self._client = client
        self._model = model

    async def propose(self, board: BoardState, memory: str) -> InsightProposal:
        user = (
            f"The board currently says:\n{board.digest()}\n\n"
            f"{memory}\n\n"
            "Do you have something worth saying? Remember: usually you do not."
        )
        response = await self._client.chat.completions.parse(
            model=self._model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ],
            response_format=InsightProposal,
            max_completion_tokens=300,
        )
        parsed = response.choices[0].message.parsed
        # A model that returns nothing parsable is treated as "nothing to say"
        # rather than an error — silence is always a safe fallback here.
        return parsed or InsightProposal(speak=False)

    async def classify_mode(self, utterance: str) -> ModeDecision:
        response = await self._client.chat.completions.parse(
            model=self._model,
            messages=[
                {"role": "system", "content": CLASSIFIER_PROMPT},
                {"role": "user", "content": utterance},
            ],
            response_format=ModeDecision,
            max_completion_tokens=60,
        )
        # Anything unparsable falls through to being treated as a question,
        # which is the safer of the two mistakes.
        return response.choices[0].message.parsed or ModeDecision(is_mode_command=False)

    async def answer(
        self, query: str, board: BoardState | None, memory: str
    ) -> AsyncIterator[str]:
        board_text = board.digest() if board is not None else "(nothing read yet)"
        user = (
            f"The board currently says:\n{board_text}\n\n"
            f"{memory}\n\n"
            f"They just asked, out loud: {query!r}"
        )
        stream = await self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ],
            max_completion_tokens=250,
            stream=True,
        )
        async for chunk in stream:
            if not chunk.choices:
                continue
            fragment = chunk.choices[0].delta.content
            if fragment:
                yield fragment


# --------------------------------------------------------------------------
# engine
# --------------------------------------------------------------------------


class InsightEngine:
    def __init__(
        self,
        model: InsightModel,
        cooldown_s: float = 25.0,
        novelty_threshold: float = NOVELTY_THRESHOLD,
    ) -> None:
        self._model = model
        self._cooldown_s = cooldown_s
        self._novelty_threshold = novelty_threshold

    async def consider(self, session: Session, now: float | None = None) -> GateDecision:
        """Run the proactive trigger for a freshly settled board."""
        now = time.time() if now is None else now
        board = session.board

        if not session.proactive_enabled:
            return GateDecision(False, "ask-only mode")
        if board is None:
            return GateDecision(False, "no board state yet")
        if board.is_blank:
            return GateDecision(False, "board is blank")
        # A voice turn in flight always wins — never talk over the user (§3.7).
        if session.reactive_in_flight:
            return GateDecision(False, "reactive turn in flight")

        # Cooldown first: when we're not allowed to speak anyway, don't pay for
        # a model call to find out what we wouldn't have said.
        elapsed = session.seconds_since_spoken(now)
        if elapsed < self._cooldown_s:
            return GateDecision(False, f"cooldown ({elapsed:.0f}s of {self._cooldown_s:.0f}s)")

        try:
            proposal = await self._model.propose(board, session.memory_digest())
        except Exception as exc:  # noqa: BLE001 - a broken engine must stay quiet
            log.warning("insight model failed, staying quiet: %s", exc)
            return GateDecision(False, f"model error: {exc}")

        if not proposal.speak or not proposal.text.strip():
            return GateDecision(False, "model chose silence")

        if not is_novel(proposal.text, session.insight_log(), self._novelty_threshold):
            return GateDecision(False, "too close to something already said")

        insight = Insight(
            speak=True,
            category=proposal.category,
            text=proposal.text.strip(),
            confidence=proposal.confidence,
            references=proposal.references,
            ts=now,
        )
        session.record_insight(insight)
        return GateDecision(True, "surfaced", insight)

    async def resolve_mode(self, utterance: str) -> ModeDecision:
        """Decide whether an utterance is a mode command before answering it.

        The keyword pre-filter runs first and for free, so ordinary questions
        never pay for the classifier call and stay on the fast path.
        """
        if not looks_like_mode_command(utterance):
            return ModeDecision(is_mode_command=False)
        try:
            return await self._model.classify_mode(utterance)
        except Exception as exc:  # noqa: BLE001 - fall back to answering it
            log.warning("mode classification failed, treating as a question: %s", exc)
            return ModeDecision(is_mode_command=False)

    async def answer(self, session: Session, query: str) -> AsyncIterator[str]:
        """Reactive trigger: they asked, so this always answers (§3.7).

        No speak gate and no cooldown — the only thing optimised here is
        latency, so fragments are yielded as they arrive for streaming TTS.
        Perception is *not* re-run; the cached board state is used, which keeps
        vision cost decoupled from how much someone talks (§5).
        """
        try:
            async for fragment in self._model.answer(
                query, session.board, session.memory_digest()
            ):
                yield fragment
        except Exception as exc:  # noqa: BLE001 - never leave the user hanging
            log.warning("answer stream failed: %s", exc)
            yield "Sorry — I couldn't get an answer together just then."


def build_insight_engine() -> InsightEngine:
    if settings.use_mock:
        log.warning("insight engine running in MOCK mode (no OPENAI_API_KEY)")
        return InsightEngine(MockInsightModel(), settings.insight_cooldown_s)

    from openai import AsyncOpenAI

    return InsightEngine(
        OpenAIInsightModel(
            AsyncOpenAI(api_key=settings.openai_api_key, timeout=30.0),
            settings.insight_model,
        ),
        settings.insight_cooldown_s,
    )
