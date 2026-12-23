"""Stand-ins with set delays, so the pipeline is tested without any model."""
import asyncio
import time
from dataclasses import dataclass

import numpy as np

from p16_agent import SAMPLE_RATE_HZ
from p16_agent.agent import Agent, Settings
from p16_agent.ears import TurnEars
from p16_agent.line import SimLine
from p16_agent.voice import to_pcm16


def tone(seconds: float, hz: float = 200.0) -> bytes:
    """A buzz with harmonics: enough for the energy detector to call it a voice."""
    t = np.arange(int(seconds * SAMPLE_RATE_HZ)) / SAMPLE_RATE_HZ
    return to_pcm16(0.25 * sum(np.sin(2 * np.pi * hz * k * t) / k for k in range(1, 6)))


class FakeStt:
    def __init__(self, delay_s=0.05, text="hello"):
        self.delay_s, self.text, self.lengths = delay_s, text, []

    def recognize(self, pcm):
        self.lengths.append(len(pcm) / 2 / SAMPLE_RATE_HZ)
        time.sleep(self.delay_s)
        return self.text

    async def transcribe(self, pcm):
        self.lengths.append(len(pcm) / 2 / SAMPLE_RATE_HZ)
        await asyncio.sleep(self.delay_s)
        return self.text


class FakeBrain:
    def __init__(self, pieces=("One.", "Two."), delay_s=0.05):
        self.pieces, self.delay_s, self.first_token_at, self.closed, self.given = pieces, delay_s, 0.0, 0, 0

    async def reply(self, task):
        try:
            for piece in self.pieces:
                await asyncio.sleep(self.delay_s)
                self.first_token_at = self.first_token_at or time.monotonic()
                self.given += 1
                yield piece
        finally:
            self.closed += 1


class FakeVoice:
    def __init__(self, delay_s=0.05, seconds=0.3):
        self.delay_s, self.seconds, self.stopped, self.spoken = delay_s, seconds, 0, []

    async def speak(self, text):
        try:
            await asyncio.sleep(self.delay_s)
        except asyncio.CancelledError:
            self.stopped += 1
            raise
        self.spoken.append(text)
        return tone(self.seconds, 300)


@dataclass
class FakeMove:
    kind: str = "step"
    task: str = "task"
    fixed: str = "A fixed sentence of a normal length."
    urgent: str = ""


class FakeDialogue:
    def __init__(self, refuse=()):
        self.refuse, self.steps, self.undone, self.done = refuse, 0, 0, False

    def next(self, text):
        self.steps += 1
        return FakeMove()

    def undo(self):
        self.undone += 1

    def allowed(self, move, piece):
        return piece not in self.refuse

    def complete(self, move, said):
        return bool(said)


def build(settings=Settings(), line=None, stt=None, brain=None, voice=None, dialogue=None, filler=b"", stop_ms=300, on_event=None):
    return Agent(line or SimLine(), TurnEars("ours", stop_ms=stop_ms, pause_ms=100), stt or FakeStt(), brain or FakeBrain(),
                 voice or FakeVoice(), dialogue or FakeDialogue(), settings, filler, on_event)


def call(agent, script, limit_s=8.0):
    """Run a call and the caller's script side by side. Returns the tasks left over afterwards."""
    async def main():
        async def caller():
            await asyncio.sleep(0.5)                # let the noise floor settle
            await script(agent)
            agent.line.hang_up()
        async with asyncio.timeout(limit_s):
            await asyncio.gather(agent.run(), caller())
        return [t.get_name() for t in asyncio.all_tasks() if t is not asyncio.current_task()]
    return asyncio.run(main())
