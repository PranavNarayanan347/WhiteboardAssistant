# Whiteboard Copilot

An ambient second eye on a whiteboard. It watches the board, and when the board
meaningfully changes *and settles*, it reads it and decides whether it has
anything worth saying — usually it doesn't. You can also hold a key and ask it
something out loud, and it answers, grounded in the board it's currently looking at.

Implements the MVP spec: Phase 0 plus Phase 1 (vision and voice tracks).

## Running it

```bash
cp .env.example .env   # then paste your OPENAI_API_KEY in
```

```bash
backend/.venv/bin/python -m uvicorn app.main:app --app-dir backend --port 8000 --reload
```

```bash
cd frontend && npm run dev
```

Open http://localhost:5173. The client proxies `/ws` to the backend, so there's
one origin and no CORS to think about.

Without an `OPENAI_API_KEY` the backend starts in **mock mode**: perception and
the insight engine return canned output, so the whole pipeline — gate, memory,
cooldown, voice turn — still runs and is testable. `/health` reports which mode
it's in.

First boot downloads the Whisper weights (~75 MB for `base.en`). That happens at
startup, in the background, so the first spoken question doesn't pay for it.

## How it works

```
camera ──2fps──> frame-diff + settle gate ──settled only──> WS ──> perception ──> board_state
                        (client, §3.2)                                                │
                                                                                      ▼
   mic ──push-to-talk──> PCM16 ──> WS ──> Whisper ──> query ──────> INSIGHT ENGINE <── session memory
                                                                    ├─ proactive: gated, usually silent → card
                                                                    └─ reactive: never gated → streamed → TTS
```

The two loops are deliberately asymmetric. Vision defaults to silence; voice
always answers, because you asked.

### The gate is the cost lever

Frames only leave the browser when the board changed *and then stopped
changing*. Everything downstream is bounded by settle events, not framerate.

The diff runs on 64×48 grayscale thumbnails and is **illumination-invariant** —
each frame's mean brightness is removed before comparing, so lighting shifts and
auto-exposure hunting don't read as motion. Measured through the real capture
path:

| scenario | diff |
|---|---|
| static board | 0.00 |
| lights dimmed 40 levels | 0.00 (a raw diff reads 40) |
| half a line written | 1.49 |
| one full new line | 4.95 |

Thresholds are board-, camera- and lighting-specific, so the UI exposes all
three as live controls next to a running readout of the actual numbers. Tune
them against your own board — that's the open question §9 leaves open.

### Two modes, switched by voice

| mode | interjects on its own | answers questions |
|---|---|---|
| **ambient** (default) | yes, when it has something | yes |
| **ask-only** | never | yes |

In ask-only it still watches, reads and remembers the board — it just doesn't
volunteer. Switch by saying so mid-session:

> "stop interrupting me" · "only speak when I ask" · "you can jump in whenever"

It confirms out loud, and the header switch flips either way if you'd rather
click. The mode is per-session and survives a refresh.

The switch arrives on the same channel as the questions, so an utterance has to
be classified before it's answered — and that sits in the latency path. It runs
in two stages: a free keyword pre-filter rejects ordinary questions instantly, so
only a plausible-looking command pays for a model call. The classifier is biased
toward "not a command", because answering a question that was mistaken for a
setting is a much worse failure than the reverse.

### Silence by default

Three independent gates stand between a settled board and a card, and any one
can veto:

1. **Cooldown** — a hard timer, checked *before* any model call, so silence is
   also cheap.
2. **The model's own judgement**, under a prompt that forbids narrating the
   board and expects silence as the normal outcome.
3. **Novelty** — anything close to something already surfaced is suppressed.

The reason it stayed quiet is reported to the panel as a status, so the gate is
debuggable rather than mysterious.

### Turn-taking

A voice query in flight suppresses the proactive trigger — it won't talk over
you. Both pipelines run off the receive loop, so a slow vision call can't block
an incoming question, and bunched settle events coalesce to the newest frame
rather than piling up vision calls.

Perception does **not** re-run on a voice query; answers use the cached
`board_state`, so vision cost doesn't couple to how much you talk.

## Measured

| stage | time |
|---|---|
| perception (gpt-4o, 720p) | ~3.0s |
| proactive insight (gpt-4o-mini) | ~2.0s |
| ASR, warm (`base.en`, 1.2s utterance) | ~0.5s |
| reactive answer, first fragment | ~1.1s |

The voice turn lands around 1.6s from release to first audio, against the ~1–1.5s
target. Closing that gap is what §3.5's streaming-ASR swap point is for.

## Tests

```bash
backend/.venv/bin/python -m pytest
```

```bash
cd frontend && npm test
```

The gate, novelty check, session bounds, PCM conversion and streaming TTS
chunker are all pure and tested directly. The socket tests drive real
`WebSocket` sessions with stub models, including the turn-taking properties
(voice not blocked by perception, proactive suppressed mid-turn, frames
coalescing).

## Checking it on a real board

This is the risk that matters most (§6), and it needs real photographs — glare,
bad angles, tired marker, actual handwriting:

```bash
backend/.venv/bin/python backend/scripts/read_board.py board1.jpg board2.jpg
```

It prints the summary, typed regions with boxes, and the raw transcription for
each, so you can see what it actually read before trusting anything built on top.

## Swap points

Each stage is isolated behind a small protocol, per §8:

- **Perception** — `Perceiver` in `backend/app/perception.py` → a self-hosted VLM
- **ASR** — `Transcriber` in `backend/app/asr.py` → hosted streaming ASR, or a bigger local model via `WHISPER_MODEL`
- **Insight** — `InsightModel` in `backend/app/insight.py`, kept separate from perception on purpose
- **TTS** — `StreamingSpeaker` in `frontend/src/speech.ts` → a hosted streaming voice

## Not built (deliberately deferred)

Projections back onto the board, proactive voice-out, wake word (push-to-talk
only for now), open-mic listening, multi-board, auth, persistence across sessions.
