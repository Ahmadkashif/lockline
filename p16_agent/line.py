"""The phone line: a simulated one in real time, and a sound card for the owner.

What it is: SimLine ticks every 20 ms. Each tick hands one caller frame to the
agent and takes one agent frame to "play". Both sides are recorded in stereo
on the same clock, so the recording can check the log.
Why it exists in a voice agent: latency only means something against a clock
that does not wait. No microphone is opened here. Only SoundCard does that,
and only the `live` command uses it.
"""
from __future__ import annotations

import asyncio
import time
from collections import deque
from typing import AsyncIterator

import numpy as np

from p16_agent import FRAME_BYTES, FRAME_MS, FRAME_SAMPLES, SAMPLE_RATE_HZ, SEED
from p16_agent.voice import first_sound, last_sound

TICK_S = FRAME_MS / 1000
SPEAKER_AHEAD_FRAMES = 20               # 400 ms: play() waits when this much is still unheard
INPUT_QUEUE_FRAMES = 100                # 2 s: a slower listener loses frames, as on a real device
LINE_NOISE = 0.0008                     # about -62 dBFS, so the line is never digitally silent
SILENCE = bytes(FRAME_BYTES)


class Playback:
    """The queue in front of the speaker, shared by both kinds of line."""

    def __init__(self, ahead_frames: int | None = SPEAKER_AHEAD_FRAMES):
        self.waiting: deque[bytes] = deque()
        self.ahead, self.room, self.empty = ahead_frames, asyncio.Event(), asyncio.Event()
        self.room.set()
        self.empty.set()
        self.deepest = 0
        self.played_frames = 0
        self.sounds: list[float] = []               # monotonic time of each frame that had audible sound

    # [S5] Backpressure: the voice waits here when the speaker is behind.
    async def play(self, pcm: bytes) -> None:
        for i in range(0, len(pcm), FRAME_BYTES):
            await self.room.wait()
            self.waiting.append(pcm[i:i + FRAME_BYTES].ljust(FRAME_BYTES, b"\0"))
            self.deepest = max(self.deepest, len(self.waiting))
            self.empty.clear()
            if self.ahead and len(self.waiting) >= self.ahead:
                self.room.clear()

    def take(self, at: float) -> bytes:
        """The next frame to play, or silence. Notes when a sound was heard."""
        if not self.waiting:
            return SILENCE
        frame = self.waiting.popleft()
        self.played_frames += 1
        self._taken()
        audio = np.frombuffer(frame, dtype="<i2") / 32768
        start = first_sound(audio)
        if start < len(audio):
            self.sounds.append(at + start / SAMPLE_RATE_HZ)
        return frame

    def _taken(self) -> None:
        self.room.set()
        if not self.waiting:
            self.empty.set()

    async def drain(self) -> None:
        await self.empty.wait()

    # [S14] Barge-in: whatever was not played yet must never be heard.
    def flush(self) -> int:
        dropped = len(self.waiting) * FRAME_SAMPLES
        self.waiting.clear()
        self.room.set()
        self.empty.set()
        return dropped

    def mark(self) -> int:
        return len(self.sounds)

    def first_sound_after(self, mark: int) -> float | None:
        return self.sounds[mark] if mark < len(self.sounds) else None

    def talking_on(self, ahead_frames: int = 10) -> bool:
        """Audible right now, and at least 200 ms more sound is waiting: silence soon after this can only be a stop."""
        now = bool(self.sounds) and time.monotonic() - self.sounds[-1] < 2 * TICK_S
        later = np.frombuffer(b"".join(list(self.waiting)[ahead_frames:]), dtype="<i2") / 32768
        return now and len(later) > 0 and first_sound(later) < len(later)

    def last_sound(self) -> float:
        """When the last audible frame finished."""
        return self.sounds[-1] + TICK_S if self.sounds else 0.0


class SimLine(Playback):
    """A caller and a speaker made of arrays, moving at the speed of real time."""

    def __init__(self, ahead_frames: int | None = SPEAKER_AHEAD_FRAMES, echo: float = 0.0, seed: int = SEED):
        super().__init__(ahead_frames)
        self.echo, self.random = echo, np.random.default_rng(seed)
        self.caller: deque[np.ndarray] = deque()
        self.arrived: asyncio.Queue[bytes | None] = asyncio.Queue(INPUT_QUEUE_FRAMES)
        self.left: list[bytes] = []
        self.right: list[bytes] = [SILENCE]         # what is played at tick k is heard one frame after what was captured
        self.started, self.ticks, self.lost, self.latest_tick_s = 0.0, 0, 0, 0.0
        self.running = True

    def clock(self, stream_s: float) -> float:
        return self.started + stream_s

    def say(self, pcm: bytes) -> tuple[float, float]:
        """The caller speaks now. Returns when the first and last audible samples are captured."""
        audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        begin_s = (self.ticks + len(self.caller)) * TICK_S
        for i in range(0, len(audio), FRAME_SAMPLES):
            self.caller.append(np.pad(audio[i:i + FRAME_SAMPLES], (0, max(0, FRAME_SAMPLES - len(audio[i:])))))
        return self.clock(begin_s + first_sound(audio) / SAMPLE_RATE_HZ), self.clock(begin_s + last_sound(audio) / SAMPLE_RATE_HZ)

    def _tick(self) -> None:
        voice = self.caller.popleft() if self.caller else 0.0
        heard = voice + self.random.normal(0, LINE_NOISE, FRAME_SAMPLES)
        if self.echo:
            heard = heard + self.echo * np.frombuffer(self.right[-1], dtype="<i2") / 32768
        frame = (np.clip(heard, -1, 1) * 32767).astype("<i2").tobytes()
        self.ticks += 1
        self.left.append(frame)
        self.right.append(self.take(max(self.clock(self.ticks * TICK_S), time.monotonic())))
        try:
            self.arrived.put_nowait(frame)
        except asyncio.QueueFull:
            self.lost += 1

    # [S2] The clock of the whole build: one frame in and one frame out every 20 ms.
    async def run(self) -> None:
        self.started = time.monotonic()
        while self.running:
            due = self.clock((self.ticks + 1) * TICK_S)
            await asyncio.sleep(max(0.0, due - time.monotonic()))
            self.latest_tick_s = max(self.latest_tick_s, time.monotonic() - due)
            while self.clock((self.ticks + 1) * TICK_S) <= time.monotonic():
                self._tick()

    async def frames(self) -> AsyncIterator[bytes]:
        while (frame := await self.arrived.get()) is not None:
            yield frame

    def hang_up(self) -> None:
        self.running = False
        while self.arrived.full():
            self.arrived.get_nowait()
        self.arrived.put_nowait(None)

    def stereo(self) -> np.ndarray:
        """Left is the caller, right is the agent. One column each, 16-bit."""
        n = min(len(self.left), len(self.right))
        sides = [np.frombuffer(b"".join(side[:n]), dtype="<i2") for side in (self.left, self.right)]
        return np.stack(sides, axis=1)


class SoundCard(Playback):
    """The owner's microphone and speaker. Used by `live` only, never in the build."""

    def __init__(self, input_device=None, output_device=None):
        super().__init__()
        self.devices = (input_device, output_device)
        self.arrived: asyncio.Queue[bytes | None] = asyncio.Queue(INPUT_QUEUE_FRAMES)
        self.started, self.lost, self.running, self.loop = 0.0, 0, True, None

    def _taken(self) -> None:
        """take() runs on the sound card's thread here, and asyncio events are not thread-safe."""
        self.loop.call_soon_threadsafe(super()._taken)

    def clock(self, stream_s: float) -> float:
        return self.started + stream_s

    def _arrive(self, frame: bytes) -> None:
        try:
            self.arrived.put_nowait(frame)
        except asyncio.QueueFull:
            self.lost += 1

    # [S2] The sound card calls from its own thread, so frames cross over with call_soon_threadsafe.
    async def run(self) -> None:
        import sounddevice

        self.loop, self.started = asyncio.get_running_loop(), time.monotonic()

        def callback(indata, outdata, _frames, _times, _status):
            self.loop.call_soon_threadsafe(self._arrive, bytes(indata))
            outdata[:] = self.take(time.monotonic())

        with sounddevice.RawStream(samplerate=SAMPLE_RATE_HZ, blocksize=FRAME_SAMPLES, dtype="int16", channels=1,
                                   device=self.devices, callback=callback):
            while self.running:
                await asyncio.sleep(0.1)

    async def frames(self) -> AsyncIterator[bytes]:
        while (frame := await self.arrived.get()) is not None:
            yield frame

    def hang_up(self) -> None:
        self.running = False
        self._arrive(None)
