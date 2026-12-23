"""Is the caller speaking, and have they finished?

What it is: a voice activity detector plus a stop timer. "pause" comes first,
after a short silence, and lets the agent start work it may throw away.
"end" comes when the silence lasted long enough to answer.
Why it exists in a voice agent: this wait is part of every answer. Too short
cuts people off, too long feels slow. P3 builds the detector from scratch.
"""
from __future__ import annotations

import numpy as np

from p03_endpointer.vad.energy_vad import AGENT_PROFILE, EnergyVAD
from p16_agent import FRAME_MS, SAMPLE_RATE_HZ
from p16_agent.stages import SpeechEvent

PAUSE_MS = 200
STOP_MS = 800                           # patient, and free: early work fills the wait (see the step table)
SILERO_WINDOW = 512                     # 32 ms, the only size the 16 kHz model takes
SILERO_ON, SILERO_OFF = 0.5, 0.35


class P3Detector:
    """Energy above a tracked noise floor."""

    def __init__(self, pause_ms: int, min_speech_ms: int):
        self.vad = EnergyVAD(SAMPLE_RATE_HZ, config=AGENT_PROFILE, hangover_ms=pause_ms, min_speech_ms=min_speech_ms)

    def push(self, audio: np.ndarray) -> list[tuple[str, float]]:
        return [(e.kind, e.time_s) for e in self.vad.process(audio)]


class SileroDetector:
    """A small neural network, one probability per 32 ms."""

    def __init__(self, pause_ms: int, min_speech_ms: int):
        from silero_vad import load_silero_vad

        self.model = load_silero_vad(onnx=True)
        self.model.reset_states()
        self.pause_s, self.min_s = pause_ms / 1000, min_speech_ms / 1000
        self.buffer, self.now_s = np.zeros(0, dtype=np.float32), 0.0
        self.since, self.last, self.speaking = None, 0.0, False

    def push(self, audio: np.ndarray) -> list[tuple[str, float]]:
        import torch

        self.buffer, out = np.concatenate([self.buffer, audio]), []
        while len(self.buffer) >= SILERO_WINDOW:
            window, self.buffer = self.buffer[:SILERO_WINDOW], self.buffer[SILERO_WINDOW:]
            out += self._step(float(self.model(torch.from_numpy(window.copy()), SAMPLE_RATE_HZ)))
        return out

    def _step(self, probability: float) -> list[tuple[str, float]]:
        begin, self.now_s = self.now_s, self.now_s + SILERO_WINDOW / SAMPLE_RATE_HZ
        if probability >= (SILERO_OFF if self.since is not None else SILERO_ON):
            self.since, self.last = begin if self.since is None else self.since, self.now_s
            if not self.speaking and self.now_s - self.since >= self.min_s:
                self.speaking = True
                return [("speech_start", self.since)]
        elif self.speaking and self.now_s - self.last >= self.pause_s:
            self.speaking, self.since = False, None
            return [("speech_end", self.last)]
        elif not self.speaking:
            self.since = None
        return []


class TurnEars:
    """Adds the second, longer silence that ends the turn."""

    def __init__(self, detector: str = "silero", stop_ms: int = STOP_MS, pause_ms: int = PAUSE_MS, min_speech_ms: int = 60):
        self.pause_ms = min(pause_ms, stop_ms)
        self.detector = {"ours": P3Detector, "silero": SileroDetector}[detector](self.pause_ms, min_speech_ms)
        self.stop_s, self.now_s, self.last_speech_s, self.open = stop_ms / 1000, 0.0, 0.0, False

    # [S4] Two silences: a short one to start work early, a longer one to answer.
    def push(self, frame: bytes) -> list[SpeechEvent]:
        self.now_s += FRAME_MS / 1000
        out = []
        for kind, at_s in self.detector.push(np.frombuffer(frame, dtype="<i2").astype(np.float32) / 32768):
            if kind == "speech_start":
                self.open = False
                out.append(SpeechEvent("start", at_s, self.now_s))
            else:
                self.open, self.last_speech_s = True, at_s
                out.append(SpeechEvent("pause", at_s, self.now_s))
        if self.open and self.now_s - self.last_speech_s >= self.stop_s:
            self.open = False
            out.append(SpeechEvent("end", self.last_speech_s, self.now_s))
        return out
