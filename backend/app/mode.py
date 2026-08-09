"""Telling apart "answer this" from "change when you speak".

The system runs in one of two modes:

  * **ambient** — it watches and interjects on its own when it has something,
    and answers questions. The spec's default posture.
  * **ask-only** — it stays quiet no matter what it notices, and speaks only
    when asked. Everything else is unchanged; the board is still read and
    remembered, it just doesn't volunteer.

You switch by saying so. The hard part is that the switch arrives on the same
channel as the questions, so a spoken utterance has to be classified before it
is answered. That classification sits directly in the latency path, so it runs
in two stages: a free keyword pre-filter rejects the overwhelming majority of
utterances (real questions) instantly, and only a plausible-looking mode command
pays for a model call.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from pydantic import BaseModel

log = logging.getLogger("whiteboard.mode")

#: Cheap pre-filter. Deliberately over-inclusive: a false positive costs one
#: small model call, while a false negative silently ignores the user.
_MODE_HINTS = re.compile(
    r"\b("
    r"interject|interrupt(?:ing|ions?)?|chime in|jump in|butt in|pipe up|weigh in|"
    r"speak up|stop talking|don'?t talk|be quiet|stay quiet|keep quiet|quiet down|"
    r"shut up|say nothing|silent|silence|mute|unmute|"
    r"proactive|ambient|passive|"
    r"only when i ask|unless i ask|when i ask you|if i ask|"
    r"leave me alone|let me (?:work|think)|stop bugging|"
    r"mode"
    r")\b",
    re.IGNORECASE,
)


class ModeDecision(BaseModel):
    """What the classifier concluded about one utterance."""

    #: True when the person is instructing the system about *when* to speak,
    #: rather than asking something about the board.
    is_mode_command: bool
    #: Only meaningful when `is_mode_command`. True = interject freely.
    enable_proactive: bool = False


@dataclass(frozen=True)
class Mode:
    proactive: bool

    @property
    def name(self) -> str:
        return "ambient" if self.proactive else "ask-only"


CLASSIFIER_PROMPT = """\
Someone is working at a whiteboard with an assistant watching it. You are given \
one thing they just said out loud. Decide whether it is an instruction about \
WHEN THE ASSISTANT SHOULD SPEAK, or anything else.

It is a mode command only if they are telling the assistant to start or stop \
volunteering observations on its own. Examples:
  - "stop interrupting me" -> mode command, enable_proactive = false
  - "only speak when I ask you" -> mode command, enable_proactive = false
  - "be quiet unless I ask" -> mode command, enable_proactive = false
  - "you can jump in whenever" -> mode command, enable_proactive = true
  - "tell me if you spot something" -> mode command, enable_proactive = true
  - "go ahead and interject" -> mode command, enable_proactive = true

It is NOT a mode command if they are asking about the board or its content, \
even if the wording overlaps. Examples:
  - "what are we missing here" -> not a mode command
  - "read me the third column" -> not a mode command
  - "what should I ask the customer" -> not a mode command
  - "is this mode of pricing normal" -> not a mode command

When it is ambiguous, prefer NOT a mode command — answering a question that was \
mistaken for a setting is a much worse failure than the reverse.\
"""


def looks_like_mode_command(text: str) -> bool:
    """Free pre-filter: could this plausibly be about when to speak?"""
    return bool(_MODE_HINTS.search(text))


def confirmation(mode: Mode) -> str:
    """Spoken acknowledgement. Deterministic — no reason to pay a model for this."""
    if mode.proactive:
        return "Got it — I'll speak up when I notice something."
    return "Got it — I'll stay quiet unless you ask."
