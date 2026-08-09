"""Step 5: the speak gate. Silence is the default and each gate can veto alone."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.insight import (
    SYSTEM_PROMPT,
    GateDecision,
    InsightEngine,
    InsightProposal,
    MockInsightModel,
    OpenAIInsightModel,
    is_novel,
    similarity,
)
from app.schemas import BoardState, Insight, Region
from app.session import Session

FUNNEL_GAP = "The funnel has no step between trial and paid — what's the conversion trigger?"


def board(summary: str = "GTM plan") -> BoardState:
    return BoardState(
        summary=summary,
        regions=[
            Region(id="r1", type="list", content="Free / Pro $20", bbox=[0, 0, 0.5, 0.4]),
            Region(id="r2", type="diagram", content="visitors -> trial -> paid", bbox=[0, 0.5, 0.6, 0.3]),
        ],
        raw_transcription="PRICING\nFree\nPro $20",
    )


def session_with_board(**kwargs) -> Session:
    session = Session(session_id="s1", **kwargs)
    session.record_board(board())
    return session


class ScriptedModel:
    """Returns queued proposals; records how many times it was actually called."""

    def __init__(self, *proposals: InsightProposal) -> None:
        self.queue = list(proposals)
        self.calls = 0

    async def propose(self, board_state, memory):
        self.calls += 1
        return self.queue.pop(0) if self.queue else InsightProposal(speak=False)


def speaking(text: str = FUNNEL_GAP) -> InsightProposal:
    return InsightProposal(
        speak=True, category="gap", text=text, confidence=0.7, references=["r2"]
    )


# -- novelty (pure) --------------------------------------------------------


def test_identical_text_is_not_novel() -> None:
    assert similarity(FUNNEL_GAP, FUNNEL_GAP) == pytest.approx(1.0)
    assert not is_novel(FUNNEL_GAP, [FUNNEL_GAP])


def test_reworded_repeat_is_caught() -> None:
    reworded = "What's the conversion trigger? The funnel has no step between trial and paid."
    assert not is_novel(reworded, [FUNNEL_GAP])


def test_genuinely_different_insight_is_novel() -> None:
    other = "Team $50 is priced below Pro on a per-seat basis."
    assert is_novel(other, [FUNNEL_GAP])


def test_novelty_against_an_empty_log() -> None:
    assert is_novel(FUNNEL_GAP, [])


def test_similarity_handles_empty_text() -> None:
    assert similarity("", FUNNEL_GAP) == 0.0


# -- the gates -------------------------------------------------------------


async def test_speaks_when_everything_clears() -> None:
    model = ScriptedModel(speaking())
    decision = await InsightEngine(model, cooldown_s=25).consider(session_with_board(), now=1000)

    assert decision.speak
    assert decision.insight is not None
    assert decision.insight.category == "gap"
    assert decision.insight.references == ["r2"]


async def test_stays_quiet_with_no_board() -> None:
    model = ScriptedModel(speaking())
    decision = await InsightEngine(model).consider(Session(session_id="s1"))
    assert not decision.speak
    assert decision.reason == "no board state yet"
    assert model.calls == 0


async def test_stays_quiet_on_a_blank_board() -> None:
    session = Session(session_id="s1")
    session.record_board(BoardState(summary="blank board", regions=[], raw_transcription=""))
    model = ScriptedModel(speaking())

    decision = await InsightEngine(model).consider(session)
    assert not decision.speak
    assert decision.reason == "board is blank"
    assert model.calls == 0


async def test_cooldown_blocks_without_paying_for_a_model_call() -> None:
    session = session_with_board()
    session.record_insight(Insight(speak=True, category="gap", text="prior", ts=1000.0))
    model = ScriptedModel(speaking())

    decision = await InsightEngine(model, cooldown_s=25).consider(session, now=1010.0)

    assert not decision.speak
    assert "cooldown" in decision.reason
    assert model.calls == 0, "the cooldown must short-circuit before the model call"


async def test_speaks_again_once_the_cooldown_expires() -> None:
    session = session_with_board()
    session.record_insight(Insight(speak=True, category="gap", text="prior", ts=1000.0))
    model = ScriptedModel(speaking())

    decision = await InsightEngine(model, cooldown_s=25).consider(session, now=1030.0)
    assert decision.speak
    assert model.calls == 1


async def test_model_silence_is_respected() -> None:
    decision = await InsightEngine(ScriptedModel(InsightProposal(speak=False))).consider(
        session_with_board(), now=1000
    )
    assert not decision.speak
    assert decision.reason == "model chose silence"


async def test_speak_true_with_empty_text_is_treated_as_silence() -> None:
    proposal = InsightProposal(speak=True, category="gap", text="   ")
    decision = await InsightEngine(ScriptedModel(proposal)).consider(session_with_board(), now=1000)
    assert not decision.speak


async def test_repeat_is_suppressed_even_when_the_model_wants_to_speak() -> None:
    session = session_with_board()
    session.record_insight(Insight(speak=True, category="gap", text=FUNNEL_GAP, ts=0.0))
    model = ScriptedModel(speaking(FUNNEL_GAP))

    decision = await InsightEngine(model, cooldown_s=25).consider(session, now=1000.0)

    assert not decision.speak
    assert decision.reason == "too close to something already said"
    assert model.calls == 1


async def test_a_broken_model_stays_quiet_rather_than_erroring() -> None:
    class Broken:
        async def propose(self, board_state, memory):
            raise RuntimeError("429 rate limited")

    decision = await InsightEngine(Broken()).consider(session_with_board(), now=1000)
    assert not decision.speak
    assert "model error" in decision.reason


async def test_a_voice_turn_in_flight_suppresses_the_proactive_trigger() -> None:
    session = session_with_board()
    session.reactive_in_flight = True
    model = ScriptedModel(speaking())

    decision = await InsightEngine(model).consider(session, now=1000)

    assert not decision.speak
    assert decision.reason == "reactive turn in flight"
    assert model.calls == 0


async def test_surfacing_records_it_so_the_next_one_is_gated() -> None:
    session = session_with_board()
    engine = InsightEngine(ScriptedModel(speaking(), speaking("A totally different point")), cooldown_s=25)

    first = await engine.consider(session, now=1000.0)
    assert first.speak
    assert session.insight_log() == [FUNNEL_GAP]

    # Immediately after, the cooldown it just started blocks the next one.
    second = await engine.consider(session, now=1005.0)
    assert not second.speak
    assert "cooldown" in second.reason


async def test_a_quiet_decision_leaves_the_cooldown_untouched() -> None:
    session = session_with_board()
    engine = InsightEngine(ScriptedModel(InsightProposal(speak=False), speaking()), cooldown_s=25)

    assert not (await engine.consider(session, now=1000.0)).speak
    # Staying quiet must not start a cooldown, or one silence would mute the next.
    assert (await engine.consider(session, now=1001.0)).speak


# -- request assembly ------------------------------------------------------


async def test_openai_model_sends_board_and_memory() -> None:
    captured: dict = {}

    async def parse(**kwargs):
        captured.update(kwargs)
        message = SimpleNamespace(parsed=InsightProposal(speak=False))
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(parse=parse)))
    session = session_with_board()
    session.record_insight(Insight(speak=True, category="gap", text="already said this", ts=0.0))

    await OpenAIInsightModel(client, "gpt-4o-mini").propose(session.board, session.memory_digest())

    system, user = captured["messages"]
    assert system["content"] == SYSTEM_PROMPT
    assert "visitors -> trial -> paid" in user["content"]
    assert "already said this" in user["content"]
    assert captured["model"] == "gpt-4o-mini"


async def test_unparsable_model_output_becomes_silence() -> None:
    async def parse(**kwargs):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=None))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(parse=parse)))
    proposal = await OpenAIInsightModel(client, "gpt-4o-mini").propose(board(), "")
    assert proposal.speak is False


async def test_mock_model_speaks_once_then_quiets() -> None:
    model = MockInsightModel()
    assert (await model.propose(board(), "")).speak
    assert not (await model.propose(board(), "")).speak


def test_gate_decision_defaults_to_no_insight() -> None:
    assert GateDecision(False, "why").insight is None


# -- through the socket ----------------------------------------------------


def test_a_card_reaches_the_client_then_the_cooldown_holds() -> None:
    import base64

    from fastapi.testclient import TestClient

    from app.main import app
    from app.perception import MockPerceiver
    from app.session import SessionStore

    app.state.perceiver = MockPerceiver()
    app.state.insight_engine = InsightEngine(MockInsightModel(), cooldown_s=25)
    app.state.sessions = SessionStore()
    image = base64.b64encode(b"jpeg").decode()

    def send_frame(ws) -> list[dict]:
        ws.send_json({"type": "frame", "image": image})
        return [ws.receive_json() for _ in range(4)]

    with TestClient(app).websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello", "session_id": "s_cards"})
        ws.receive_json()

        card = send_frame(ws)[-1]
        assert card["type"] == "insight"
        assert card["speak"] is True
        assert card["category"] == "gap"
        assert "conversion trigger" in card["text"]

        # A second settle right away must not produce another card.
        quiet = send_frame(ws)[-1]
        assert quiet["type"] == "status"
        assert quiet["stage"] == "insight"
        assert "cooldown" in quiet["detail"]
