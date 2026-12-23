"""The one-command demo: one lockout call with an interruption, then where the time went.

Why it exists in a voice agent: the answer to "is it fast enough?" is
something you hear. The call runs in real time with the real models. The
caller is a recorded synthetic voice, and the recording is stereo: caller
left, agent right.
"""
from __future__ import annotations

import shutil
import subprocess
from dataclasses import asdict

from p16_agent.console import play_call, text_waterfall
from p16_agent.measure import quote_right
from p16_agent.caller import load_calls

DEMO_CALL = "x01"
INTERRUPT_AFTER_S = 1.6                 # just after the price is heard


def run(config, save: str, audio: bool, interrupt_after_s: float = INTERRUPT_AFTER_S) -> None:
    print("Lockline demo. Whisper base.en hears, Qwen2.5-0.5B words the sentence, Kokoro-82M speaks. All on this machine.\n")
    agent, _ = play_call(DEMO_CALL, config, interrupt_after_s, save)
    turns = [asdict(t) for t in agent.turns]
    truth = load_calls("demo")[0]["truth"]
    print(f"\njob ticket: {agent.dialogue.ticket.address}, {agent.dialogue.ticket.place}, {agent.dialogue.ticket.lock}, "
          f"quote and callback {'right' if quote_right(turns, truth) else 'WRONG'} ({truth['price']} dollars, {truth['callback']} minutes)")
    print("\nwhere the time went, from the caller's last word:")
    for trace, turn in zip(agent.turns, turns):
        if trace.answer_ms and trace.t_tts_first_audio:
            print(f"\n  turn {trace.turn}: first sound after {trace.answer_ms:.0f} ms\n{text_waterfall(turn)}")
    print(f"\nrecording: {save} (caller left, agent right)")
    if audio and shutil.which("aplay"):
        subprocess.run(["aplay", "-q", save], check=False)
    elif audio:
        print("aplay not found, so nothing was played")
