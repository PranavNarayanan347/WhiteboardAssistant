"""Speech-to-text for the reactive path (spec §3.5).

Local Whisper-class model, kept behind a `Transcriber` protocol so the hosted
streaming-ASR swap point stays open.

The mic is push-to-talk, so an utterance is short and bounded by the button.
That lets v0.1 transcribe once on release rather than running a true streaming
decoder — the latency cost is one short decode, and the reactive turn recovers
it by streaming the LLM answer and TTS instead of waiting on them.

Why there is no incremental decoding here, having tried it: the obvious trick
is to decode while the user is still talking and commit a stable prefix, so
only the tail is left at release. It does not work with this model. Whisper
returns a *single* segment spanning the whole utterance for continuous speech,
so the segment always ends at the live edge and no prefix is ever safe to
commit. Forcing a boundary by decoding a truncated prefix is worse — it
confabulates an ending ("what are we missing in this pricing?" from the first
1.5s of "...pricing plan and how should we...") and that error would be what
gets committed. Measured on a 3.6s utterance: no change at release (0.68s ->
0.69s) for 4.3s of extra CPU. Real streaming needs a streaming-capable decoder,
which is exactly what the §3.5 swap point is for.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Protocol

import numpy as np

from .config import settings

log = logging.getLogger("whiteboard.asr")

SAMPLE_RATE = 16_000
#: Ignore stray button taps that couldn't contain a real question.
MIN_UTTERANCE_S = 0.25


class Transcriber(Protocol):
    async def transcribe(self, pcm16: bytes) -> str: ...

    async def warmup(self) -> None:
        """Pay the model load cost at startup instead of on the first question."""
        ...


def pcm16_to_float32(pcm16: bytes) -> np.ndarray:
    """Whisper wants mono float32 in [-1, 1]; the wire carries little-endian PCM16."""
    if len(pcm16) % 2:
        pcm16 = pcm16[:-1]  # drop a torn trailing byte rather than misalign everything
    return np.frombuffer(pcm16, dtype="<i2").astype(np.float32) / 32768.0


def duration_s(pcm16: bytes) -> float:
    return len(pcm16) / 2 / SAMPLE_RATE


class MockTranscriber:
    """Returns a fixed question so the voice path is testable without the model."""

    def __init__(self, text: str = "what are we missing here") -> None:
        self.text = text
        self.calls = 0

    async def transcribe(self, pcm16: bytes) -> str:
        self.calls += 1
        return "" if duration_s(pcm16) < MIN_UTTERANCE_S else self.text

    async def warmup(self) -> None:
        return None


class FasterWhisperTranscriber:
    def __init__(self, model_name: str, compute_type: str = "int8") -> None:
        self._model_name = model_name
        self._compute_type = compute_type
        self._model = None
        self._lock = asyncio.Lock()

    async def _ensure_model(self):
        """Load once, off the event loop — the first load also downloads weights."""
        async with self._lock:
            if self._model is None:
                from faster_whisper import WhisperModel

                started = time.perf_counter()
                self._model = await asyncio.to_thread(
                    WhisperModel, self._model_name, device="cpu", compute_type=self._compute_type
                )
                log.info(
                    "loaded whisper '%s' in %.1fs", self._model_name, time.perf_counter() - started
                )
        return self._model

    async def warmup(self) -> None:
        """Load (and on a fresh machine, download) the weights up front.

        Cold this costs ~18s; paying it at boot keeps the first real voice query
        inside the ~1-1.5s budget instead of blowing it by an order of magnitude.
        """
        try:
            await self._ensure_model()
        except Exception as exc:  # noqa: BLE001 - the server still serves vision
            log.error("whisper warmup failed, voice will be unavailable: %s", exc)

    async def transcribe(self, pcm16: bytes) -> str:
        if duration_s(pcm16) < MIN_UTTERANCE_S:
            return ""

        model = await self._ensure_model()
        audio = pcm16_to_float32(pcm16)
        started = time.perf_counter()

        def run() -> str:
            segments, _ = model.transcribe(
                audio,
                language="en",
                beam_size=1,  # greedy: this is the latency-critical stage
                vad_filter=True,
                condition_on_previous_text=False,
            )
            return "".join(segment.text for segment in segments).strip()

        text = await asyncio.to_thread(run)
        log.info(
            "asr: %.1fs audio -> %.2fs decode -> %r",
            duration_s(pcm16),
            time.perf_counter() - started,
            text,
        )
        return text


def build_transcriber() -> Transcriber:
    if settings.mock_asr:
        log.warning("ASR running in MOCK mode")
        return MockTranscriber()
    return FasterWhisperTranscriber(settings.whisper_model, settings.whisper_compute_type)
