"""The scripted caller: answers the question it was asked, waits like a person, or interrupts.

What it is: calls written by hand with the right slots and the right price,
spoken in advance by Kokoro voices the agent does not use, and played into
the line in real time.
Why it exists in a voice agent: latency needs the exact moment a caller
stopped talking, 50 times, the same way each time. Every name, street and
price is invented. Real callers are harder than these.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
from functools import lru_cache

import numpy as np
import soxr

from p16_agent import CALLER_AUDIO_DIR, CALLER_VOICES, CALLS_DIR, SAMPLE_RATE_HZ, SEED, VOICE_RATE_HZ
from p16_agent.voice import first_sound, last_sound, to_pcm16

REACTION_S = (0.3, 0.8)                 # how long a caller waits before answering
MAX_TURNS = 10
INTERRUPTIONS = {"car": "Wait, sorry, it's a chip key.", "home": "Wait, sorry, it's a smart lock.", "business": "Wait, sorry, it's a deadbolt."}


def load_calls(split: str) -> list[dict]:
    return [json.loads(line) for line in (CALLS_DIR / f"{split}.jsonl").read_text().splitlines()]


def voice_for(call_id: str) -> str:
    return CALLER_VOICES[int(call_id[1:]) % len(CALLER_VOICES)]


@lru_cache(maxsize=len(CALLER_VOICES))
def _speaker(voice: str):
    from p16_agent.voice import Kokoro
    return Kokoro(voice=voice, threads=4)


def clip(text: str, voice: str) -> bytes:
    """16 kHz PCM of one line, cut to the speech itself. Made once, then read from disk."""
    path = CALLER_AUDIO_DIR / f"{voice}-{hashlib.sha256(text.encode()).hexdigest()[:12]}.pcm"
    if not path.exists():
        audio = soxr.resample(_speaker(voice).synthesize(text), VOICE_RATE_HZ, SAMPLE_RATE_HZ)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(to_pcm16(audio[first_sound(audio):last_sound(audio)]))
    return path.read_bytes()


def lines_of(call: dict) -> list[str]:
    return [call[k] for k in ("opening", "address", "place", "lock", "after")] + list(INTERRUPTIONS.values())


def prepare(calls: list[dict]) -> None:
    """Make all the audio before anything is timed, then let the speakers go."""
    for call in calls:
        for text in lines_of(call):
            clip(text, voice_for(call["id"]))
    _speaker.cache_clear()


async def while_talking(line, after_s: float, give_up_s: float = 6.0) -> bool:
    """Wait for the agent's first sound, then `after_s`, then for a moment when it is audibly speaking."""
    mark, begin = line.mark(), asyncio.get_running_loop().time()
    while line.first_sound_after(mark) is None and asyncio.get_running_loop().time() - begin < give_up_s:
        await asyncio.sleep(0.005)
    await asyncio.sleep(after_s)
    while not line.talking_on():
        if asyncio.get_running_loop().time() - begin > after_s + give_up_s:
            return False
        await asyncio.sleep(0.005)
    return True


class ScriptedCaller:
    """Listens for the agent's events and speaks into the line."""

    def __init__(self, call: dict, line, interrupt_after_s: float | None = None, over_sound: bool = False):
        self.call, self.line, self.interrupt_after_s, self.over_sound = call, line, interrupt_after_s, over_sound
        self.random = np.random.default_rng([SEED, int(call["id"][1:])])
        self.events: asyncio.Queue = asyncio.Queue()
        self.stopped_at: float | None = None
        self.interruptions: list[float] = []        # when each one was first audible

    def on_event(self, kind: str, data) -> None:
        self.events.put_nowait((kind, data))

    def _speak(self, text: str) -> float:
        began, self.stopped_at = self.line.say(clip(text, voice_for(self.call["id"])))
        return began

    def _answer_to(self, step: str) -> str:
        return {"address": self.call["address"], "place": self.call["place"], "lock": self.call["lock"]}.get(step, self.call["after"])

    async def run(self) -> None:
        """Speak, wait for the answer to end, react, speak. Hang up after the goodbye."""
        last, turns = self.call["opening"], 0
        while turns < MAX_TURNS:
            kind, data = await self.events.get()
            if kind == "ready":
                self._speak(last)
            elif kind == "speaking" and self.interrupt_after_s is not None and data == "quote":
                if self.over_sound:
                    if not await while_talking(self.line, self.interrupt_after_s):
                        continue
                else:
                    await asyncio.sleep(self.interrupt_after_s)
                self.interrupt_after_s, last = None, INTERRUPTIONS[self.call["truth"]["place"]]
                self.interruptions.append(self._speak(last))
            elif kind == "answered":
                turns += 1
                if data.step == "confirm":
                    break
                await asyncio.sleep(float(self.random.uniform(*REACTION_S)))
                last = last if data.step == "again" else self._answer_to(data.step)
                self._speak(last)
        self.line.hang_up()
