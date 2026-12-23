"""One record per turn on one monotonic clock, and a heartbeat for the event loop.

Why it exists in a voice agent: "it feels slow" can't be fixed. A waterfall
says which stage to fix. The heartbeat catches the classic asyncio bug, a
blocking call that freezes every other task.
"""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

HEARTBEAT_S = 0.01
STALL_LIMIT_MS = 50

# The spec's eight moments, in pipeline order.
MOMENTS = ("t_speech_end", "t_vad_stop", "t_eot_decision", "t_stt_final", "t_llm_first_token", "t_first_sentence",
           "t_tts_first_audio", "t_playback_start")


@dataclass
class TurnTrace:
    turn: int
    t_speech_end: float = 0.0
    t_vad_stop: float = 0.0
    t_eot_decision: float = 0.0
    t_stt_final: float = 0.0
    t_llm_first_token: float = 0.0
    t_first_sentence: float = 0.0
    t_tts_first_audio: float = 0.0
    t_playback_start: float = 0.0
    t_filler_start: float = 0.0             # a ready-made sentence, never counted as the answer
    speech_end_from: str = "detector"       # "caller clip" when the exact end is known
    heard: str = ""
    step: str = ""
    said: str = ""
    used_fixed: bool = False                # the check refused the model's words
    interrupted: bool = False
    wasted_starts: int = 0                  # early work thrown away because the caller went on
    extra: dict = field(default_factory=dict)

    @property
    def answer_ms(self) -> float | None:
        """Last word to first audible answer: the headline."""
        return (self.t_playback_start - self.t_speech_end) * 1000 if self.t_playback_start and self.t_speech_end else None


class Heartbeat:
    """Asks to be woken every 10 ms and writes down how late it was."""

    def __init__(self):
        self.worst_ms, self.stalls = 0.0, []

    # [S3] If this wakes up late, something blocked the loop.
    async def run(self) -> None:
        while True:
            before = time.monotonic()
            await asyncio.sleep(HEARTBEAT_S)
            late_ms = (time.monotonic() - before - HEARTBEAT_S) * 1000
            self.worst_ms = max(self.worst_ms, late_ms)
            if late_ms > STALL_LIMIT_MS:
                self.stalls.append(round(late_ms, 1))


def save_turns(path: Path, turns: list[TurnTrace], call_id: str, **about) -> None:
    with open(path, "a") as handle:
        for turn in turns:
            handle.write(json.dumps({"call": call_id} | about | asdict(turn) | {"answer_ms": turn.answer_ms}) + "\n")


def load_turns(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
