"""Show a call while it happens, then its waterfall in text."""
from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import asdict
from pathlib import Path

import soundfile

from p16_agent import FRAME_MS, SAMPLE_RATE_HZ, SHARED_CORES
from p16_agent.agent import State

BAR_MS = 60                             # one character in the text waterfall
STAGES = (("waiting for the end of the turn", "t_speech_end", "t_eot_decision"), ("speech to text", "t_vad_stop", "t_stt_final"),
          ("model, first piece", "t_stt_final", "t_first_sentence"), ("voice, first piece", "t_first_sentence", "t_tts_first_audio"),
          ("into the speaker", "t_tts_first_audio", "t_playback_start"))


def spans(turn: dict) -> list[tuple[str, float, float]]:
    """Each stage as (name, start, end) in ms after the caller's last word."""
    start = turn["t_speech_end"]
    rows = []
    for name, a, b in STAGES:
        begin, end = turn[a], turn[b]
        if name == "speech to text" and not begin:
            begin = turn["t_eot_decision"]
        if name == "into the speaker":
            begin = max(begin, turn["t_eot_decision"])
        rows.append((name, (begin - start) * 1000, (end - start) * 1000))
    return rows


def text_waterfall(turn: dict) -> str:
    lines = []
    for name, begin, end in spans(turn):
        left, width = max(0, round(begin / BAR_MS)), max(1, round((end - begin) / BAR_MS))
        lines.append(f"    {name:<32}{' ' * left}{'#' * width} {end - begin:.0f} ms")
    return "\n".join(lines)


class LivePrinter:
    """Prints each event with its time in the call."""

    def __init__(self):
        self.agent, self.words = None, ""

    def ready(self, agent) -> None:
        self.agent = agent

    def __call__(self, kind: str, data) -> None:
        now = self.agent.line.played_frames * FRAME_MS / 1000
        if kind == "state" and data is State.INTERRUPTED:
            print(f"{now:6.1f} s  [interrupted: the agent goes quiet]")
        elif kind == "turn":
            print(f"{now:6.1f} s  heard  {data.heard or '(nothing)'}\n          said   {data.said}"
                  + ("  [cut off]" if data.interrupted else "") + ("  [fixed sentence]" if data.used_fixed else "")
                  + (f"\n          answer after {data.answer_ms:.0f} ms" if data.answer_ms else ""), flush=True)


def play_call(call_id: str, config, interrupt_after_s: float | None, save: str | None):
    from p16_agent.caller import load_calls, prepare
    from p16_agent.session import Models, run_call

    call = next(c for c in load_calls({"d": "dev", "t": "test", "x": "demo"}[call_id[0]]) if c["id"] == call_id)
    prepare([call])
    models, printer = Models(config), LivePrinter()
    print(f"call {call_id}, simulated caller, invented prices, on {SHARED_CORES}" + (f", fault: {config.inject}" if config.inject else ""))
    agent, caller = asyncio.run(run_call(call, models, config, interrupt_after_s, printer, printer.ready))
    models.close()
    ticket = agent.dialogue.ticket
    print(f"ticket: {ticket.address}, {ticket.place}, {ticket.lock}")
    for stop, began in zip(agent.barge_ins, caller.interruptions):
        print(f"barge-in: quiet {(stop['last_sound'] - began) * 1000:.0f} ms after the caller's first sound")
    print(f"event loop: worst delay {agent.heartbeat.worst_ms:.0f} ms, {len(agent.heartbeat.stalls)} over 50 ms; deepest speaker queue {agent.line.deepest * 20} ms; tasks left over {len(agent.orphans)}")
    if save:
        Path(save).parent.mkdir(parents=True, exist_ok=True)
        soundfile.write(save, agent.line.stereo(), SAMPLE_RATE_HZ)
        zero = agent.line.clock(0.0)
        turns = [asdict(t) | {"gap": [round(t.t_speech_end - zero, 3), round(t.t_playback_start - zero, 3)]} for t in agent.turns]
        Path(save).with_suffix(".json").write_text(json.dumps({"turns": turns, "interrupted_at": [round(b - zero, 3) for b in caller.interruptions]}))
    sys.stdout.flush()
    return agent, caller


def live(config, hour: int, input_device, output_device, headphones: bool) -> None:
    """The owner's own voice, through the real microphone. Never used in the build."""
    from dataclasses import replace as changed

    from p16_agent.agent import Agent, Settings
    from p16_agent.ears import TurnEars
    from p16_agent.line import SoundCard
    from p16_agent.lockout import LockoutDialogue
    from p16_agent.session import Models

    models, printer, line = Models(config), LivePrinter(), SoundCard(input_device, output_device)
    settings = Settings(config.streaming, config.early, config.queue_size)
    if not headphones:
        print("no --headphones: interrupting is off, because the agent would hear itself and stop")
        settings = changed(settings, cancel_on_barge_in=False)
    agent = Agent(line, TurnEars(config.vad, config.stop_ms, config.pause_ms), models.stt, models.brain, models.voice,
                  LockoutDialogue(hour), settings, models.filler if config.filler else b"")

    def tell(kind, data):
        printer(kind, data)
        if kind == "answered" and data.step == "confirm":
            line.hang_up()
    agent.tell, printer.agent = tell, agent
    try:
        asyncio.run(agent.run(models.greeting))
    except KeyboardInterrupt:
        print("stopped")
    models.close()
