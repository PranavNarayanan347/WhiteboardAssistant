#!/usr/bin/env python
"""Run one photo through perception and print the board state it produced.

This is the handwriting reality-check the spec calls for in the first two days
(§6): point it at real, messy boards — glare, bad angles, tired marker — and see
what actually comes back before building anything on top of it.

    backend/.venv/bin/python backend/scripts/read_board.py board.jpg
"""

from __future__ import annotations

import asyncio
import base64
import mimetypes
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.perception import (  # noqa: E402
    MockPerceiver,
    PerceptionError,
    build_perceiver,
    perception_label,
)


async def main(paths: list[str]) -> int:
    perceiver = build_perceiver()
    # Whether this is mocked depends on the configured provider, not on any one
    # key, so ask the perceiver that was actually built.
    if isinstance(perceiver, MockPerceiver):
        print(
            "Perception is in mock mode — this would not exercise a real model.\n"
            "Set the API key for your PERCEPTION_PROVIDER in .env to check handwriting.",
            file=sys.stderr,
        )
        return 2

    failures = 0

    for path_str in paths:
        path = Path(path_str)
        if not path.is_file():
            print(f"!! {path}: not a file", file=sys.stderr)
            failures += 1
            continue

        mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
        payload = base64.b64encode(path.read_bytes()).decode()

        print(f"\n=== {path.name}  ({len(payload) // 1365} KB as base64, {mime}) ===")
        started = time.perf_counter()
        try:
            board = await perceiver.read_board(payload, mime)
        except PerceptionError as exc:
            print(f"!! perception failed: {exc}", file=sys.stderr)
            failures += 1
            continue

        print(f"took {time.perf_counter() - started:.2f}s using {perception_label()}")
        print(f"summary: {board.summary}")
        for region in board.regions:
            print(f"  [{region.id}] {region.type:<8} {region.content}")
            if region.bbox:
                box = ", ".join(f"{v:.2f}" for v in region.bbox)
                print(f"           bbox({box})")
        print("--- raw transcription ---")
        print(board.raw_transcription or "(nothing legible)")

    return 1 if failures else 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__, file=sys.stderr)
        raise SystemExit(2)
    raise SystemExit(asyncio.run(main(sys.argv[1:])))
