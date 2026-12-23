"""Put the real parts together and run one call. Every knob ends up here."""
from __future__ import annotations

import asyncio
import gc
from dataclasses import dataclass, replace

from p16_agent.agent import Agent, Settings
from p16_agent.caller import ScriptedCaller
from p16_agent.ears import PAUSE_MS, STOP_MS, TurnEars
from p16_agent.line import SPEAKER_AHEAD_FRAMES, SimLine
from p16_agent.lockout import LockoutDialogue

GREETING = "Locksmith line. What's happened?"
FILLER = "Okay, one moment."
ECHO_GAIN = 0.3
INJECTIONS = ("blocking-call", "unbounded-queue", "no-cancel", "echo", "wrong-price", "empty-stt")


@dataclass(frozen=True)
class Config:
    vad: str = "silero"
    stop_ms: int = STOP_MS
    pause_ms: int = PAUSE_MS
    stt: str = "base.en"
    stt_window_s: int = 10
    early: str = "all"
    streaming: bool = True
    first_piece: str = "clause"
    trim: bool = True
    voice_model: str = "full"
    queue_size: int = 2
    filler: bool = False
    threads_stt: int = 4
    threads_llm: int = 4
    threads_tts: int = 4
    inject: str = ""


# The starting point: nothing overlaps, long wait, whole sentences.
BASELINE = Config(stt_window_s=30, early="none", streaming=False, first_piece="sentence", trim=False)
TUNED = Config()
CONFIGS = {"baseline": BASELINE, "streaming": replace(BASELINE, streaming=True), "tuned": TUNED}


class Models:
    """Loaded once and shared by every call in a run."""

    def __init__(self, config: Config):
        from p16_agent.brain import Qwen
        from p16_agent.stt import Whisper
        from p16_agent.voice import Kokoro

        self.stt = Whisper(config.stt, threads=config.threads_stt, window_s=config.stt_window_s)
        self.brain = Qwen(threads=config.threads_llm, first_piece=config.first_piece)
        self.voice = Kokoro(model=config.voice_model, threads=config.threads_tts, trim=config.trim)
        self.greeting, self.filler = (asyncio.run(self.voice.speak(text)) for text in (GREETING, FILLER))
        self.stt.recognize(self.greeting)                           # first calls are slow: make them now
        self.brain.model.create_completion(self.brain.prompt("Task: say goodbye."), max_tokens=2)
        gc.collect()
        gc.freeze()                                                 # model objects are never garbage: keep the collector short

    def close(self) -> None:
        for part in (self.stt, self.brain, self.voice):
            part.close()


class WrongPriceBrain:
    """A fault: the model swaps in a price of its own."""

    def __init__(self, brain):
        self.brain = brain

    @property
    def first_token_at(self):
        return self.brain.first_token_at

    async def reply(self, task):
        async for piece in self.brain.reply(task):
            yield piece.replace(" dollars", " dollars less, so 50 dollars") if "dollars" in piece else piece


class DeafOnce:
    """A fault: the first transcript comes back empty."""

    def __init__(self, stt):
        self.stt, self.calls = stt, 0

    def recognize(self, pcm):
        return self.stt.recognize(pcm)

    async def transcribe(self, pcm):
        self.calls += 1
        return "" if self.calls == 1 else await self.stt.transcribe(pcm)


async def run_call(call: dict, models: Models, config: Config, interrupt_after_s: float | None = None, on_event=None, agent_ready=None, over_sound: bool = False):
    """One scripted call in real time. Returns the agent and the caller."""
    inject = config.inject
    line = SimLine(ahead_frames=None if inject == "unbounded-queue" else SPEAKER_AHEAD_FRAMES, echo=ECHO_GAIN if inject == "echo" else 0.0)
    caller = ScriptedCaller(call, line, interrupt_after_s, over_sound)

    def tell(kind, data):
        caller.on_event(kind, data)
        if on_event:
            on_event(kind, data)

    settings = Settings(streaming=config.streaming, early=config.early, queue_size=0 if inject == "unbounded-queue" else config.queue_size,
                        cancel_on_barge_in=inject != "no-cancel", blocking_stt=inject == "blocking-call")
    agent = Agent(line, TurnEars(config.vad, config.stop_ms, config.pause_ms), DeafOnce(models.stt) if inject == "empty-stt" else models.stt,
                  WrongPriceBrain(models.brain) if inject == "wrong-price" else models.brain, models.voice, LockoutDialogue(call["hour"]),
                  settings, models.filler if config.filler else b"", tell)
    agent.caller_stopped_at = lambda: caller.stopped_at
    if agent_ready:
        agent_ready(agent)
    talking = asyncio.create_task(caller.run(), name="caller")
    try:
        await agent.run(models.greeting)
    finally:
        talking.cancel()
        await asyncio.gather(talking, return_exceptions=True)
    agent.orphans = [t.get_name() for t in asyncio.all_tasks() if t is not asyncio.current_task()]
    return agent, caller
