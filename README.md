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
| perception (gpt-4o, 720p) | ~1.9s |
| proactive insight (gpt-4o-mini) | ~0.9s |
| ASR, warm (`base.en`, 1.2s utterance) | ~0.6s |
| reactive answer, first fragment | ~1.2s |

Settle → card is ~2.9s, inside the §5 budget of 2–4s — and on most settle events
there is no second call at all, because the cooldown short-circuits before the
model runs. Release → first audio is ~1.4s against a ~1–1.5s target.

Two things that moved these numbers, both measured rather than guessed:

- **Perception doesn't ask for bounding boxes.** Generation time dominates the
  vision call, and boxes cost ~85 output tokens for a field nothing consumes.
  A/B over 5 alternating pairs on a warm connection: 2.40s → 1.91s median
  (**21% faster**, 254 → 169 output tokens) with no loss in transcription
  quality. `Region.bbox` stays in the contract for whenever region
  highlighting gets built. Note the spread is wide — the same call ranged
  1.69–3.88s across runs, so treat any single timing as noise.
- **Whisper model size is the live ASR lever.** Measured on the same clips,
  all three transcribed correctly: `tiny.en` 0.30s, `base.en` 0.61s, `small.en`
  2.16s. `base.en` is the default because those clips are clean synthetic
  speech — they say nothing about the product names and acronyms §6 warns
  about, which is where the small models fall down. Set `WHISPER_MODEL=tiny.en`
  and try it on your own voice; the transcript is echoed back so misreads are
  visible.

What did **not** work: decoding incrementally while the user is still speaking.
See the note at the top of `backend/app/asr.py` — Whisper returns one segment
for a continuous utterance, so no prefix is ever safe to commit.

### Perception can run on Claude instead

Handwriting is the §6 risk, and a second vendor is the cheapest way to tell
whether a bad read is the board or the model. `PERCEPTION_PROVIDER=claude` moves
that one stage; the insight engine and ASR don't move, so a swap changes one
variable at a time. Four reads of the same board:

| provider / model | median | regions |
|---|---|---|
| `openai/gpt-4o` | 1.9s | 2–3 |
| `claude/claude-sonnet-5` | 3.5s | 3, every time |
| `claude/claude-opus-5` | 5.5s | 3, every time |
| `claude/claude-haiku-4-5` | — | unusable |

Opus is the most capable and the wrong choice: at ~5.5s it alone exceeds the
§5 settle-to-card budget of 2–4s. Sonnet is the usable Claude option, and still
costs roughly double gpt-4o. Haiku is excluded on correctness, not speed — about
one read in three came back as truncated JSON, and the ones that parsed often
had an empty `regions` list with only the raw transcription filled in. Raising
`max_tokens` didn't help; it stops with `end_turn` after ~70 tokens, so it's
breaking the structured-output contract rather than running out of room.

Support for the tuning parameters doesn't follow model family — `sonnet-5` takes
`effort` but rejects `fallbacks`, and the 4-5 models take neither. Sending an
unsupported one is a hard 400, so rather than keep a capability table that goes
stale every time a model ships, `perception_claude.py` drops each parameter the
first time a model refuses it and remembers that for the process.

## Tests

```bash
cd backend && .venv/bin/python -m pytest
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

- **Perception** — `Perceiver` in `backend/app/perception.py` → a self-hosted VLM.
  A second implementation already exists in `perception_claude.py`; select it
  with `PERCEPTION_PROVIDER=claude`.
- **ASR** — `Transcriber` in `backend/app/asr.py` → hosted streaming ASR, or a bigger local model via `WHISPER_MODEL`
- **Insight** — `InsightModel` in `backend/app/insight.py`, kept separate from perception on purpose
- **TTS** — `StreamingSpeaker` in `frontend/src/speech.ts` → a hosted streaming voice

## Not built (deliberately deferred)

Projections back onto the board, proactive voice-out, wake word (push-to-talk
only for now), open-mic listening, multi-board, auth, persistence across sessions.
