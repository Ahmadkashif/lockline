"""The pipeline with fake stages: order, overlap, cancellation, shutdown."""
import ast
import asyncio
import time

import numpy as np
import pytest

from p16_agent import PACKAGE_DIR, SAMPLE_RATE_HZ
from p16_agent.agent import Settings, State
from p16_agent.line import Playback, SimLine
from p16_agent.tests.fakes import FakeBrain, FakeDialogue, FakeStt, FakeVoice, build, call, tone
from p16_agent.voice import first_sound, last_sound


async def one_turn(agent):
    _, agent.stop = agent.line.say(tone(0.6))
    agent.caller_stopped_at = lambda: agent.stop
    while not agent.turns:
        await asyncio.sleep(0.02)


def test_one_turn_and_no_orphan_tasks():
    agent = build()
    assert call(agent, one_turn) == []
    turn = agent.turns[0]
    order = [turn.t_speech_end, turn.t_vad_stop, turn.t_stt_final, turn.t_llm_first_token, turn.t_first_sentence, turn.t_tts_first_audio]
    assert order == sorted(order) and turn.t_eot_decision <= turn.t_playback_start and turn.said == "One. Two."
    assert turn.t_eot_decision - turn.t_speech_end == pytest.approx(0.3, abs=0.06)


def test_streaming_beats_one_after_the_other():
    slow = dict(brain=lambda: FakeBrain(("One.", "Two.", "Three."), 0.2), voice=lambda: FakeVoice(0.2))
    times = {}
    for streaming in (True, False):
        agent = build(Settings(streaming=streaming, early="none"), brain=slow["brain"](), voice=slow["voice"]())
        call(agent, one_turn)
        times[streaming] = agent.turns[0].answer_ms
    assert times[True] < times[False] - 300


def test_early_start_hides_the_work_inside_the_wait():
    times = {}
    for early in ("none", "all"):
        agent = build(Settings(early=early))
        call(agent, one_turn)
        times[early] = agent.turns[0].answer_ms
    assert times["all"] < times["none"] - 80


def test_a_pause_is_not_the_end():
    """The caller stops for 200 ms and goes on. Early work is dropped, the step is undone, and all the words are kept."""
    agent = build()

    async def script(agent):
        agent.line.say(tone(0.6))
        await asyncio.sleep(0.8)
        await one_turn(agent)
    call(agent, script)
    assert len(agent.turns) == 1 and agent.turns[0].wasted_starts == 1
    assert agent.dialogue.steps - agent.dialogue.undone == 1 and agent.stt.lengths[-1] > 1.3


def test_barge_in_goes_quiet_and_drops_old_sound():
    voice = FakeVoice(0.02, seconds=3.0)
    agent = build(voice=voice)

    async def script(agent):
        agent.line.say(tone(0.6))
        while agent.state is not State.SPEAKING:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.4)
        agent.began, _ = agent.line.say(tone(0.5))
        while len(agent.turns) < 1:
            await asyncio.sleep(0.01)
        agent.waiting_after = len(agent.line.waiting)
        await asyncio.sleep(0.1)
    assert call(agent, script) == []
    assert agent.turns[0].interrupted and agent.waiting_after == 0 and agent.brain.closed >= 1
    assert (agent.barge_ins[0]["last_sound"] - agent.began) * 1000 < 300
    assert agent.dialogue.undone == 1                       # they heard too little of it


def test_an_error_in_a_stage_ends_the_call_cleanly():
    class Broken(FakeVoice):
        async def speak(self, text):
            raise RuntimeError("no voice")

    async def main():
        agent = build(voice=Broken())

        async def script():
            await asyncio.sleep(0.5)
            agent.line.say(tone(0.6))
        with pytest.raises(ExceptionGroup):
            async with asyncio.timeout(5):
                await asyncio.gather(agent.run(), script())
        return [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
    assert asyncio.run(main()) == []


def test_a_refused_piece_is_replaced_and_never_spoken():
    agent = build(brain=FakeBrain(("That is 5.", "More.")), dialogue=FakeDialogue(refuse=("That is 5.",)))
    call(agent, one_turn)
    assert agent.voice.spoken == ["A fixed sentence of a normal length."] and agent.turns[0].used_fixed


def test_heartbeat_sees_a_blocking_call():
    calm, frozen = build(), build(Settings(blocking_stt=True), stt=FakeStt(0.3))
    call(calm, one_turn)
    call(frozen, one_turn)
    assert max(frozen.heartbeat.stalls) > 250 and calm.heartbeat.worst_ms < 100


def test_filler_is_logged_apart_from_the_answer():
    agent = build(stt=FakeStt(0.6), filler=tone(0.2))
    call(agent, one_turn)
    turn = agent.turns[0]
    assert 0 < turn.t_filler_start < turn.t_playback_start


def test_queue_is_bounded():
    async def main():
        playback = Playback(ahead_frames=5)
        task = asyncio.create_task(playback.play(tone(1.0)))
        await asyncio.sleep(0.05)
        depth, waiting = playback.deepest, not task.done()
        task.cancel()
        return depth, waiting
    assert asyncio.run(main()) == (5, True)


def test_log_matches_the_stereo_recording():
    agent = build()
    call(agent, one_turn)
    sides = agent.line.stereo() / 32768
    caller_end = last_sound(np.where(np.abs(sides[:, 0]) > 0.02, sides[:, 0], 0)) / SAMPLE_RATE_HZ
    answer = first_sound(sides[:, 1]) / SAMPLE_RATE_HZ
    assert (answer - caller_end) * 1000 == pytest.approx(agent.turns[0].answer_ms, abs=20)


def test_frames_arrive_in_real_time():
    line = SimLine()

    async def main():
        async def listen():
            return [frame async for frame in line.frames()]
        async def stop():
            await asyncio.sleep(1.0)
            line.hang_up()
        start = time.monotonic()
        frames, _, _ = await asyncio.gather(listen(), stop(), line.run())
        return len(frames), time.monotonic() - start
    count, seconds = asyncio.run(main())
    assert count * 0.02 == pytest.approx(seconds, abs=0.1)


def test_agent_is_small_and_generic():
    source = (PACKAGE_DIR / "agent.py").read_text()
    names = {alias.name if isinstance(node, ast.Import) else node.module for node in ast.walk(ast.parse(source))
             if isinstance(node, (ast.Import, ast.ImportFrom)) for alias in node.names}
    assert len(source.splitlines()) < 600
    assert not names & {"p16_agent.lockout", "p16_agent.brain", "p16_agent.voice", "p16_agent.stt", "llama_cpp", "onnxruntime", "faster_whisper"}


def test_only_one_place_opens_a_sound_device():
    users = [p.name for p in PACKAGE_DIR.glob("*.py") if "import sounddevice" in p.read_text()]
    assert users == ["line.py"]


def test_no_frame_is_lost_during_the_greeting():
    """Lost frames made the stream clock run behind, and an 800 ms wait looked like 433 ms."""
    agent = build(stop_ms=600)

    async def main():
        async def caller():
            await asyncio.sleep(2.0)
            agent.caller_stopped_at = (lambda end: lambda: end)(agent.line.say(tone(0.6))[1])
            await asyncio.sleep(2.5)
            agent.line.hang_up()
        await asyncio.gather(agent.run(greeting=tone(1.5)), caller())
    asyncio.run(main())
    trace = agent.turns[0]
    assert agent.line.lost == 0
    assert 0.55 <= trace.t_eot_decision - trace.t_speech_end <= 0.9


def test_the_greeting_can_be_interrupted():
    agent = build()

    async def main():
        async def caller():
            await asyncio.sleep(0.6)
            agent.line.say(tone(0.6))
            await asyncio.sleep(2.0)
            agent.line.hang_up()
        await asyncio.gather(agent.run(greeting=tone(4.0)), caller())
    asyncio.run(main())
    assert agent.barge_ins[0]["dropped_ms"] > 0 and len(agent.turns) == 1


def test_the_demo_prints_a_waterfall_for_every_answer(monkeypatch, capsys):
    """It once crashed after the call, because the turn's answer time was missing from the saved fields."""
    from types import SimpleNamespace

    from p16_agent import demo
    from p16_agent.trace import TurnTrace

    turn = TurnTrace(1, 10.0, 10.2, 10.8, 10.5, 10.6, 10.9, 11.9, 12.0, step="quote", said="75 dollars, 10 minutes")
    ticket = SimpleNamespace(address="92 Cinder Lane", place="car", lock="chip key")
    agent = SimpleNamespace(turns=[turn], dialogue=SimpleNamespace(ticket=ticket))
    monkeypatch.setattr(demo, "play_call", lambda *args: (agent, None))
    demo.run(None, "unused.wav", audio=False)
    assert "turn 1: first sound after 2000 ms" in capsys.readouterr().out


def test_an_agent_that_was_already_silent_is_not_a_stop():
    from p16_agent.measure import talking

    rows = [{"kind": "interrupt", "stopped": True, "stop_ms": 100.0}, {"kind": "interrupt", "stopped": True, "stop_ms": -40.0},
            {"kind": "interrupt", "stopped": False}, {"kind": "cough", "stopped": False}]
    assert talking(rows) == [rows[0], rows[2]]


def test_a_trial_interrupts_only_while_the_agent_is_audible():
    """The first barge-in run let 9 of 30 callers begin in a silence."""
    from p16_agent.caller import while_talking

    async def go():
        line = SimLine()
        clock = asyncio.create_task(line.run())
        # 300 ms of sound, a 400 ms gap, then sound again. The offset lands in the gap.
        pcm = asyncio.create_task(line.play(tone(0.3) + bytes(2 * int(0.4 * SAMPLE_RATE_HZ)) + tone(1.0)))
        ready = await while_talking(line, 0.4)
        began, _ = line.say(tone(0.2))
        await asyncio.sleep(0.15)
        gap_over = line.sounds[0] + 0.7
        for task in (clock, pcm):
            task.cancel()
        return ready, began - gap_over, line.last_sound() - began
    ready, after_gap_s, still_talking_s = asyncio.run(go())
    assert ready and -0.05 < after_gap_s < 0.1 and still_talking_s > 0.05
