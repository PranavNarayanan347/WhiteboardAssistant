"""FastAPI app: HTTP health check + the single WebSocket the client talks over.

The socket carries both input paths (settled frames, gated audio) and every
server->client push (board state, insight cards, transcripts, answers).
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import logging
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from . import protocol
from .asr import Transcriber, build_transcriber, duration_s
from .config import settings
from .insight import InsightEngine, build_insight_engine
from .mode import Mode, confirmation
from .perception import (
    MockPerceiver,
    PerceptionError,
    Perceiver,
    build_perceiver,
    perception_label,
)
from .session import Session, SessionStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("whiteboard")

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm ASR in the background: the server is useful for vision immediately,
    # and the first spoken question doesn't pay the model load.
    warmup = getattr(app.state.transcriber, "warmup", None)
    task = asyncio.create_task(warmup()) if warmup else None
    yield
    if task:
        task.cancel()


app = FastAPI(title="Whiteboard Copilot", version="0.1.0", lifespan=lifespan)

# Built once at import so every connection shares one HTTP client / connection
# pool; tests swap it out via `app.state.perceiver`.
app.state.perceiver = build_perceiver()
app.state.insight_engine = build_insight_engine()
app.state.transcriber = build_transcriber()
app.state.sessions = SessionStore()

# The client is served by Vite on a different port in dev.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "mock_models": settings.use_mock,
        # Reported as provider/model, and reflects what was actually built —
        # a configured provider that fell back to mock says so here.
        "perception": perception_label(),
        "perception_mocked": isinstance(app.state.perceiver, MockPerceiver),
        "insight_model": settings.insight_model,
    }


class Connection:
    """One browser session. Owns the socket and dispatches inbound messages."""

    def __init__(
        self,
        ws: WebSocket,
        perceiver: Perceiver,
        insight_engine: InsightEngine,
        transcriber: Transcriber,
        sessions: SessionStore,
    ) -> None:
        self.ws = ws
        self.session_id = f"s_{uuid.uuid4().hex[:10]}"
        self.perceiver = perceiver
        self.insight_engine = insight_engine
        self.transcriber = transcriber
        self.sessions = sessions
        #: Audio accumulated since `voice_start`, held only for the current utterance.
        self._utterance = bytearray()
        #: Serialises writes — the frame and voice pipelines both send concurrently.
        self._send_lock = asyncio.Lock()
        #: The long-running pipelines, so a disconnect can cancel them.
        self._frame_task: asyncio.Task | None = None
        self._voice_task: asyncio.Task | None = None
        #: Newest frame that arrived while perception was busy (at most one).
        self._pending_frame: protocol.Frame | None = None

    @property
    def session(self) -> Session:
        """Resolved per use — `hello` can rebind this connection to a resumed id."""
        return self.sessions.get(self.session_id)

    async def send(self, message: dict[str, Any]) -> None:
        async with self._send_lock:
            await self.ws.send_json(message)

    def close(self) -> None:
        for task in (self._frame_task, self._voice_task):
            if task and not task.done():
                task.cancel()

    def _spawn(self, coro) -> asyncio.Task:
        """Run a pipeline off the receive loop, logging anything it throws."""

        async def guarded() -> None:
            try:
                await coro
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - one bad turn must not kill the socket
                log.exception("[%s] pipeline error", self.session_id)

        return asyncio.create_task(guarded())

    async def handle(self, raw: Any) -> None:
        try:
            msg = protocol.parse_client_message(raw)
        except protocol.ProtocolError as exc:
            log.warning("[%s] bad message: %s", self.session_id, exc)
            await self.send(protocol.error(str(exc)))
            return

        match msg:
            case protocol.Hello():
                if msg.session_id:
                    self.session_id = msg.session_id
                log.info("[%s] hello", self.session_id)
                # A resumed session keeps whatever mode it was left in.
                await self.send(
                    protocol.ready(self.session_id, self.session.proactive_enabled)
                )

            case protocol.SetMode():
                session = self.session
                session.proactive_enabled = msg.proactive
                log.info("[%s] mode -> %s (panel)", self.session_id, msg.proactive)
                await self.send(protocol.mode(msg.proactive))

            case protocol.Ping():
                await self.send(protocol.pong())

            case protocol.Frame():
                await self.on_frame(msg)

            case protocol.VoiceStart() | protocol.VoiceChunk() | protocol.VoiceEnd():
                await self.on_voice(msg)

    # -- pipeline entry points (filled in by later steps) ------------------

    async def on_frame(self, msg: protocol.Frame) -> None:
        # Perception takes seconds. Running it off the receive loop keeps the
        # socket reading, so a voice query fired mid-perception is picked up
        # immediately instead of queueing behind a vision call.
        if self._frame_task and not self._frame_task.done():
            # Settle events can bunch up. Keep only the newest — an older board
            # is already superseded — but never drop the change entirely, or a
            # real edit would go unseen until the next time they write.
            self._pending_frame = msg
            log.info("[%s] frame queued behind running perception", self.session_id)
            await self.send(protocol.status("perception", "queued"))
            return
        self._frame_task = self._spawn(self._drain_frames(msg))

    async def _drain_frames(self, msg: protocol.Frame) -> None:
        await self._process_frame(msg)
        while self._pending_frame is not None:
            queued, self._pending_frame = self._pending_frame, None
            await self._process_frame(queued)

    async def _process_frame(self, msg: protocol.Frame) -> None:
        log.info(
            "[%s] frame: %d b64 chars, manual=%s",
            self.session_id,
            len(msg.image),
            msg.manual,
        )
        await self.send(protocol.status("perception", "running"))
        try:
            board = await self.perceiver.read_board(msg.image)
        except PerceptionError as exc:
            log.warning("[%s] perception failed: %s", self.session_id, exc)
            await self.send(protocol.status("perception", "failed", str(exc)))
            return

        session = self.session
        session.record_board(board)
        await self.send(protocol.board_state(board))
        await self.send(
            protocol.status("perception", "ok", f"{len(board.regions)} regions")
        )

        # Proactive trigger. Almost always this decides to say nothing; the
        # reason is reported as status so the gate is debuggable, but no card
        # is pushed unless it genuinely cleared every gate.
        decision = await self.insight_engine.consider(session)
        if decision.speak and decision.insight is not None:
            log.info("[%s] insight: %s", self.session_id, decision.insight.text)
            await self.send(protocol.insight(decision.insight))
        else:
            log.info("[%s] quiet: %s", self.session_id, decision.reason)
            await self.send(protocol.status("insight", "quiet", decision.reason))

    async def on_voice(self, msg: Any) -> None:
        session = self.session

        if isinstance(msg, protocol.VoiceStart):
            self._utterance.clear()
            # Claim the turn immediately: from here until the answer is done,
            # the proactive side must not talk over the user (§3.7).
            session.reactive_in_flight = True
            await self.send(protocol.status("asr", "listening"))
            return

        if isinstance(msg, protocol.VoiceChunk):
            try:
                self._utterance.extend(base64.b64decode(msg.audio, validate=True))
            except (binascii.Error, ValueError) as exc:
                log.warning("[%s] bad audio chunk: %s", self.session_id, exc)
            return

        # voice_end: transcribe and answer off the receive loop too, so the
        # client can keep streaming (and the next utterance can start) while
        # this turn is still resolving.
        async def run_turn() -> None:
            try:
                await self._finish_utterance(session)
            finally:
                session.reactive_in_flight = False

        self._voice_task = self._spawn(run_turn())

    async def _finish_utterance(self, session: Session) -> None:
        audio = bytes(self._utterance)
        self._utterance.clear()

        await self.send(protocol.status("asr", "transcribing"))
        try:
            query = await self.transcriber.transcribe(audio)
        except Exception as exc:  # noqa: BLE001 - a failed decode isn't fatal
            log.warning("[%s] asr failed: %s", self.session_id, exc)
            await self.send(protocol.status("asr", "failed", str(exc)))
            return

        if not query:
            log.info("[%s] nothing heard in %.2fs of audio", self.session_id, duration_s(audio))
            await self.send(protocol.status("asr", "empty", "didn't catch that"))
            return

        # Show the transcript back so mangled jargon is visible, not mysterious (§6).
        await self.send(protocol.transcript(query, final=True))
        log.info("[%s] query: %r", self.session_id, query)

        # "Stop interrupting me" arrives on the same channel as "what are we
        # missing" — so decide which it is before answering it.
        decision = await self.insight_engine.resolve_mode(query)
        if decision.is_mode_command:
            await self._switch_mode(session, decision.enable_proactive)
            return

        spoken: list[str] = []
        async for fragment in self.insight_engine.answer(session, query):
            spoken.append(fragment)
            await self.send(protocol.answer(fragment, final=False))

        full = "".join(spoken).strip()
        await self.send(protocol.answer("", final=True))
        session.record_turn(query, full)

    async def _switch_mode(self, session: Session, proactive: bool) -> None:
        """Apply a spoken mode change and confirm it out loud."""
        session.proactive_enabled = proactive
        current = Mode(proactive=proactive)
        log.info("[%s] mode -> %s (voice)", self.session_id, current.name)

        await self.send(protocol.mode(proactive, spoken=True))
        # Routed as an answer so it streams into TTS like any other reply.
        reply = confirmation(current)
        await self.send(protocol.answer(reply, final=False))
        await self.send(protocol.answer("", final=True))
        session.record_turn(f"(mode: {current.name})", reply)


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    conn = Connection(
        ws,
        app.state.perceiver,
        app.state.insight_engine,
        app.state.transcriber,
        app.state.sessions,
    )
    log.info("[%s] connected", conn.session_id)
    try:
        while True:
            raw = await ws.receive_json()
            await conn.handle(raw)
    except WebSocketDisconnect:
        log.info("[%s] disconnected", conn.session_id)
    except Exception:  # noqa: BLE001 - never let one session kill the server
        log.exception("[%s] session error", conn.session_id)
    finally:
        conn.close()
        # Session state outlives the socket so a refresh can resume it; idle
        # ones are swept here rather than by a background timer.
        app.state.sessions.prune()
