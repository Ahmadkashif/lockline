"""The agent: raw asyncio tasks and bounded queues around six replaceable parts.

What it is: one task listens. When the caller pauses, a second task starts an
answer: transcribe, decide, word it, speak it, play it, all overlapping. If
the caller goes on or interrupts, that task and its children are cancelled.
Why it exists in a voice agent: this file is the voice agent. A framework
hides these queues and cancellations, and they are what breaks in production.

It imports no model and knows nothing about locksmiths. See stages.py.
"""
from __future__ import annotations

import asyncio
import time
from contextlib import aclosing
from dataclasses import dataclass
from enum import Enum
from typing import Callable

from p16_agent import FRAME_MS, FRAME_SAMPLES
from p16_agent.stages import AudioLine, Brain, Dialogue, Ears, SpeechEvent, Transcriber, Voice
from p16_agent.trace import Heartbeat, TurnTrace

BEFORE_SPEECH_FRAMES = 15               # 300 ms kept from before the detector fired, so no first sound is lost
HEARD_ENOUGH = 0.5                      # below this share of the step, an interrupted step is taken back
MS_PER_LETTER = 60                      # rough speaking speed, to judge how much of a step was heard


class State(Enum):
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    INTERRUPTED = "interrupted"


@dataclass(frozen=True)
class Settings:
    streaming: bool = True              # stages overlap. False runs them one after the other
    early: str = "all"                  # what starts at the first pause: "none", "stt" or "all"
    queue_size: int = 2                 # sentences waiting between two stages. 0 means no limit
    cancel_on_barge_in: bool = True     # False is a fault: the agent talks over the caller
    blocking_stt: bool = False          # a fault: speech to text runs on the event loop


class Reply:
    """Everything about one answer that is still being made."""

    def __init__(self, pcm: bytes, trace: TurnTrace):
        self.pcm, self.trace = pcm, trace
        self.confirmed = asyncio.Event()            # the caller has really finished: sound may go out
        self.task: asyncio.Task | None = None
        self.moved = False                          # the dialogue has taken a step
        self.move = None
        self.first_frame: int | None = None         # position in the line's output where the answer began
        self.first_mark: int | None = None


class Agent:
    def __init__(self, line: AudioLine, ears: Ears, stt: Transcriber, brain: Brain, voice: Voice, dialogue: Dialogue,
                 settings: Settings = Settings(), filler: bytes = b"", on_event: Callable[[str, object], None] | None = None):
        self.line, self.ears, self.stt, self.brain, self.voice, self.dialogue = line, ears, stt, brain, voice, dialogue
        self.settings, self.filler, self.tell = settings, filler, on_event or (lambda kind, data: None)
        self.state, self.reply, self.turns, self.barge_ins = State.LISTENING, None, [], []
        self.heartbeat = Heartbeat()
        self.recent: list[bytes] = []               # frames from the start of this turn, or the last 300 ms
        self.turn_open, self.wasted, self.group, self.greeting = False, 0, None, None
        self.caller_stopped_at: Callable[[], float | None] = lambda: None     # the simulator knows the exact time

    # ---- the life of a call ------------------------------------------------------------------

    # [S1] A task group owns every task: when the call ends, nothing is left running.
    async def run(self, greeting: bytes = b"") -> None:
        async with asyncio.TaskGroup() as group:
            self.group = group
            background = [group.create_task(self.line.run(), name="line"), group.create_task(self.heartbeat.run(), name="heartbeat")]
            try:
                self.greeting = group.create_task(self._greet(greeting), name="greeting")
                await self._listen()                # from the first frame: a frame nobody reads makes the clock wrong
            finally:
                await self._cancel_reply()
                for task in (*background, self.greeting):
                    task.cancel()

    async def _greet(self, greeting: bytes) -> None:
        if greeting:
            self._set(State.SPEAKING)
            await self.line.play(greeting)
            await self.line.drain()
            self._set(State.LISTENING)
        self.tell("ready", None)

    async def _listen(self) -> None:
        async for frame in self.line.frames():
            self.recent.append(frame)
            for event in self.ears.push(frame):
                await self._on_speech(event)
            if not self.turn_open:
                del self.recent[:-BEFORE_SPEECH_FRAMES]

    def _set(self, state: State) -> None:
        if state is not self.state:
            self.state = state
            self.tell("state", state)

    # ---- the state machine -------------------------------------------------------------------

    # [S13] LISTENING -> THINKING -> SPEAKING, and INTERRUPTED back to LISTENING.
    async def _on_speech(self, event: SpeechEvent) -> None:
        if event.kind == "start":
            self.turn_open = True
            if self.state is State.SPEAKING:
                await self._barge_in(event)
            elif self.reply:
                await self._throw_away_early_work()
        elif event.kind == "pause":
            if self.state is not State.SPEAKING and self.settings.early != "none":
                self._start_reply(event)
        elif event.kind == "end":
            self._confirm(event)

    def _start_reply(self, event: SpeechEvent) -> None:
        """Begin an answer to what was heard so far. Nothing is played before the end of the turn is sure."""
        if self.reply:
            return
        trace = TurnTrace(turn=len(self.turns) + 1, t_vad_stop=self.line.clock(event.sure_s), t_speech_end=self.line.clock(event.at_s))
        trace.wasted_starts = self.wasted
        self.reply = Reply(b"".join(self.recent), trace)
        self.reply.task = self.group.create_task(self._answer(self.reply), name="reply")   # an error here ends the call

    def _confirm(self, event: SpeechEvent) -> None:
        if self.state is State.SPEAKING:
            return
        self._start_reply(event)                    # does nothing if early work is already running
        trace = self.reply.trace
        trace.t_eot_decision = self.line.clock(event.sure_s)
        trace.t_speech_end = self.line.clock(event.at_s)
        exact = self.caller_stopped_at()
        if exact is not None:
            trace.t_speech_end, trace.speech_end_from = exact, "caller clip"
        self.wasted = 0
        self._set(State.THINKING)
        self.reply.confirmed.set()

    async def _throw_away_early_work(self) -> None:
        """The caller was only pausing. Stop, forget the step, and keep their words for the next try."""
        self.wasted = self.reply.trace.wasted_starts + 1
        await self._cancel_reply()
        self._set(State.LISTENING)

    async def _barge_in(self, event: SpeechEvent) -> None:
        reply = self.reply
        if not self.settings.cancel_on_barge_in:
            return
        self._set(State.INTERRUPTED)
        dropped = self.line.flush()                 # first go quiet, then clean up
        self.greeting.cancel()                      # does nothing once the greeting is over
        await self._cancel_reply(undo=False)
        dropped += self.line.flush()                # anything a task added while it was being stopped
        if reply:
            heard = self._heard_share(reply)
            reply.trace.interrupted = True
            reply.trace.extra["heard_share"] = round(heard, 3)
            if reply.moved and heard < HEARD_ENOUGH:
                self.dialogue.undo()                # they did not hear it, so it was not said
            self._finish(reply)
        self.barge_ins.append({"caller_from": self.line.clock(event.at_s), "noticed": self.line.clock(event.sure_s),
                               "last_sound": self.line.last_sound(), "dropped_ms": dropped // FRAME_SAMPLES * FRAME_MS})
        self.recent = self.recent[-(BEFORE_SPEECH_FRAMES + round((event.sure_s - event.at_s) * 1000 / FRAME_MS)):]
        self._set(State.LISTENING)

    def _heard_share(self, reply: Reply) -> float:
        """How much of this step reached the caller, judged by the length of its fixed sentence."""
        if reply.first_frame is None or reply.move is None:
            return 0.0
        heard_ms = (self.line.played_frames - reply.first_frame) * FRAME_MS
        return min(1.0, heard_ms / (MS_PER_LETTER * len(reply.move.fixed)))

    # [S12] Cancel, then wait until it is really over. A cancelled task still has cleaning up to do.
    async def _cancel_reply(self, undo: bool = True) -> None:
        reply, self.reply = self.reply, None
        if reply and reply.task:
            reply.task.cancel()
            await asyncio.gather(reply.task, return_exceptions=True)
            if undo and reply.moved:
                self.dialogue.undo()

    def _finish(self, reply: Reply) -> None:
        trace = reply.trace
        if reply.first_mark is not None:
            trace.t_playback_start = self.line.first_sound_after(reply.first_mark) or 0.0
        self.turns.append(trace)
        self.tell("turn", trace)

    # ---- one answer --------------------------------------------------------------------------

    # [S5] Three tasks joined by two bounded queues. Each starts on the first piece it gets.
    async def _answer(self, reply: Reply) -> None:
        trace, settings = reply.trace, self.settings
        text = self.stt.recognize(reply.pcm) if settings.blocking_stt else await self.stt.transcribe(reply.pcm)
        trace.t_stt_final, trace.heard = time.monotonic(), text
        if settings.early != "all":
            await reply.confirmed.wait()
        move = self.dialogue.next(text)
        reply.moved, reply.move, trace.step = True, move, move.kind
        words: asyncio.Queue[str | None] = asyncio.Queue(settings.queue_size)
        sound: asyncio.Queue[bytes | None] = asyncio.Queue(settings.queue_size)
        if settings.streaming:
            async with asyncio.TaskGroup() as group:
                group.create_task(self._think(reply, move, words), name="think")
                group.create_task(self._talk(reply, words, sound), name="talk")
                group.create_task(self._play(reply, sound), name="play")
        else:
            await self._one_after_the_other(reply, move)
        await self.line.drain()
        self.reply = None
        self._finish(reply)
        self.turn_open = False
        self._set(State.LISTENING)
        self.tell("answered", trace)

    async def _pieces(self, reply: Reply, move):
        """The words to speak, each one checked. A refused piece ends the model's turn."""
        if move.urgent:
            yield move.urgent
        said = ""
        async with aclosing(self.brain.reply(move.task)) as pieces:      # closed on cancel, so the model stops
            async for piece in pieces:
                if not self.dialogue.allowed(move, piece):
                    reply.trace.used_fixed = True
                    reply.trace.extra["refused"] = piece
                    break
                said += " " + piece
                yield piece
        reply.trace.t_llm_first_token = self.brain.first_token_at
        if reply.trace.used_fixed or not self.dialogue.complete(move, said):
            reply.trace.used_fixed = True
            yield move.fixed

    async def _think(self, reply: Reply, move, words: asyncio.Queue) -> None:
        async with aclosing(self._pieces(reply, move)) as pieces:
            async for piece in pieces:
                self._note_piece(reply, piece)
                await words.put(piece)              # waits here when the voice is behind
        await words.put(None)

    async def _talk(self, reply: Reply, words: asyncio.Queue, sound: asyncio.Queue) -> None:
        while (piece := await words.get()) is not None:
            pcm = await self.voice.speak(piece)
            reply.trace.t_tts_first_audio = reply.trace.t_tts_first_audio or time.monotonic()
            await sound.put(pcm)
        await sound.put(None)

    async def _play(self, reply: Reply, sound: asyncio.Queue) -> None:
        if self.filler:
            await self._play_filler(reply, sound)
        while (pcm := await sound.get()) is not None:
            await self._send(reply, pcm)

    async def _play_filler(self, reply: Reply, sound: asyncio.Queue) -> None:
        """A ready-made sentence, only if the answer isn't ready when the turn ends."""
        await reply.confirmed.wait()
        if sound.empty():
            self._set(State.SPEAKING)
            mark = self.line.mark()
            await self.line.play(self.filler)
            await self.line.drain()
            reply.trace.t_filler_start = self.line.first_sound_after(mark) or 0.0

    # [S6b] The gate: early work may be finished, but it is not heard until the turn is over.
    async def _send(self, reply: Reply, pcm: bytes) -> None:
        await reply.confirmed.wait()
        if reply.first_mark is None:
            reply.first_mark, reply.first_frame = self.line.mark(), self.line.played_frames
            self.tell("speaking", reply.trace.step)
        self._set(State.SPEAKING)
        await self.line.play(pcm)

    async def _one_after_the_other(self, reply: Reply, move) -> None:
        """The baseline: the whole text, then all the sound, then play."""
        async with aclosing(self._pieces(reply, move)) as source:
            pieces = [piece async for piece in source]
        for piece in pieces:
            self._note_piece(reply, piece)
        pcm = await self.voice.speak(" ".join(pieces))
        reply.trace.t_tts_first_audio = time.monotonic()
        await self._send(reply, pcm)

    @staticmethod
    def _note_piece(reply: Reply, piece: str) -> None:
        trace = reply.trace
        trace.t_first_sentence = trace.t_first_sentence or time.monotonic()
        trace.said = f"{trace.said} {piece}".strip()
