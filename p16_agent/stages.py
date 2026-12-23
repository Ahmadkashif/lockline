"""What each stage must be able to do. agent.py knows these shapes and nothing else.

Why it exists in a voice agent: P17 and P18 keep the pipeline and change the
parts. Any object with these methods fits, including the fakes in the tests.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import AsyncIterator, Protocol


@dataclass(frozen=True)
class SpeechEvent:
    kind: str           # "start", "pause" (maybe finished) or "end" (finished)
    at_s: float         # stream time where the speech began or stopped
    sure_s: float       # stream time when the detector was sure


class AudioLine(Protocol):
    """A phone line: 16 kHz, 16-bit, one 20 ms frame at a time, in and out."""
    def frames(self) -> AsyncIterator[bytes]: ...
    async def play(self, pcm: bytes) -> None: ...           # waits when the speaker has enough
    async def drain(self) -> None: ...                      # returns when everything was heard
    def flush(self) -> int: ...                             # drop what was not heard yet, in samples
    def clock(self, stream_s: float) -> float: ...          # stream time to the monotonic clock
    def mark(self) -> int: ...                              # a position in what was heard so far
    def first_sound_after(self, mark: int) -> float | None: ...     # when the next audible sample was played
    def last_sound(self) -> float: ...
    played_frames: int


class Ears(Protocol):
    def push(self, frame: bytes) -> list[SpeechEvent]: ...


class Transcriber(Protocol):
    async def transcribe(self, pcm: bytes) -> str: ...
    def recognize(self, pcm: bytes) -> str: ...


class Brain(Protocol):
    first_token_at: float
    def reply(self, task: str) -> AsyncIterator[str]: ...   # pieces ready to be spoken


class Voice(Protocol):
    async def speak(self, text: str) -> bytes: ...


class Move(Protocol):
    """One decided step of the conversation."""
    kind: str
    task: str
    fixed: str
    urgent: str


class Dialogue(Protocol):
    """The business. It decides the step, checks the words and can take a step back."""
    done: bool
    def next(self, text: str) -> Move: ...
    def allowed(self, move: Move, piece: str) -> bool: ...
    def complete(self, move: Move, said: str) -> bool: ...
    def undo(self) -> None: ...
