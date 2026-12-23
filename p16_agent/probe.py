"""Time each model stage alone, by thread count, before anything is built on it."""
from __future__ import annotations

import asyncio
import difflib
import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import soxr

from p16_agent import DATA_DIR, SAMPLE_RATE_HZ, SHARED_CORES, VOICE_RATE_HZ

CLAUSES = ("What address are you at?", "That will be 85 dollars,", "Is it your car, your home, or a business?")
LINES = ("I'm locked out of my car. It's a Honda.", "I'm at 214 Tamarind Street.", "It's my front door, a deadbolt.",
         "It's a smart lock on the back door of my shop.", "The address is 87 Lantern Court, unit 3.")
TASKS = ("Task: ask for the address.", "Task: ask what is locked: a car, a home or a business.",
         "Task: give the price and the callback time. Facts: price 85 dollars, callback within 20 minutes.")


def busy() -> str:
    """How busy the shared cores are right now, saved beside every timed run."""
    script = Path(__file__).resolve().parents[2] / "busy07.sh"
    reading = subprocess.run([str(script)], capture_output=True, text=True).stdout.strip() if script.exists() else "busy07.sh not found"
    return f"{reading}, load {os.getloadavg()[0]:.1f}"


def middle_and_worst(seconds: list[float]) -> str:
    return f"median {np.median(seconds) * 1000:6.0f} ms   worst {max(seconds) * 1000:6.0f} ms"


def probe_tts(threads: list[int], repeats: int, models=("full", "8bit")) -> None:
    from p16_agent.voice import Kokoro

    for model in models:
        for count in threads:
            voice = Kokoro(model=model, threads=count)
            voice.synthesize("Hello.")
            for text in CLAUSES:
                times = []
                for _ in range(repeats):
                    start = time.perf_counter()
                    audio = voice.synthesize(text)
                    times.append(time.perf_counter() - start)
                print(f"kokoro {model:<4} {count} threads  {middle_and_worst(times)}   for {len(audio) / VOICE_RATE_HZ:.2f} s of sound  {text}", flush=True)
            voice.close()


def probe_stt(threads: list[int], repeats: int, sizes=("tiny.en", "base.en")) -> None:
    from p16_agent.stt import Whisper
    from p16_agent.voice import Kokoro, to_pcm16

    caller = Kokoro(voice="am_michael", threads=4)
    clips = [to_pcm16(soxr.resample(caller.synthesize(t), VOICE_RATE_HZ, SAMPLE_RATE_HZ)) for t in LINES]
    caller.close()
    for size in sizes:
        for count in threads:
            stt = Whisper(size, threads=count)
            stt.recognize(clips[0])
            times, texts = [], []
            for _ in range(repeats):
                for clip in clips:
                    start = time.perf_counter()
                    texts.append(stt.recognize(clip))
                    times.append(time.perf_counter() - start)
            print(f"whisper {size:<7} {count} threads  {middle_and_worst(times)}", flush=True)
            stt.close()
        for said, heard in zip(LINES, texts):
            print(f"    said {said!r}  heard {heard!r}")


def probe_llm(threads: list[int], repeats: int) -> None:
    from p16_agent.brain import Qwen

    async def one(brain, task):
        start, first_piece, pieces = time.monotonic(), None, []
        async for piece in brain.reply(task):
            first_piece = first_piece or time.monotonic() - start
            pieces.append(piece)
        return brain.first_token_at - start, first_piece, time.monotonic() - start, " | ".join(pieces)

    for count in threads:
        brain = Qwen(threads=count)
        asyncio.run(one(brain, TASKS[0]))
        rows = [asyncio.run(one(brain, task)) for _ in range(repeats) for task in TASKS]
        for label, column in (("first token", 0), ("first piece", 1), ("whole reply", 2)):
            print(f"qwen q4 {count} threads  {label}  {middle_and_worst([r[column] for r in rows])}", flush=True)
        brain.close()
    for row in rows[:len(TASKS)]:
        print("   ", row[3])


def compare_voices() -> None:
    """Does the 8-bit voice still say the same words? Whisper listens to both."""
    from p16_agent.stt import Whisper
    from p16_agent.voice import Kokoro, to_pcm16

    stt = Whisper("base.en", hint=False)
    plain = lambda t: re.sub(r"[^a-z0-9 ]", "", t.lower())
    for model in ("full", "8bit"):
        voice, scores = Kokoro(model=model), []
        for text in CLAUSES + LINES:
            heard = stt.recognize(to_pcm16(soxr.resample(voice.synthesize(text), VOICE_RATE_HZ, SAMPLE_RATE_HZ)))
            scores.append(difflib.SequenceMatcher(None, plain(text), plain(heard)).ratio())
        print(f"kokoro {model}: transcript match {np.mean(scores):.3f} over {len(scores)} sentences, worst {min(scores):.3f}")
        voice.close()
    stt.close()


def probe_windows(threads: int) -> None:
    """Whisper on every dev line, by model size and by how much audio it reads."""
    from p16_agent.caller import clip, lines_of, load_calls, prepare, voice_for
    from p16_agent.stt import Whisper

    calls = load_calls("dev")
    prepare(calls)
    clips = [(text, clip(text, voice_for(c["id"]))) for c in calls for text in lines_of(c)[:5]]
    plain = lambda text: re.sub(r"[^a-z0-9 ]", "", text.lower())
    for size, window_s in (("base.en", 30), ("base.en", 10), ("tiny.en", 30), ("tiny.en", 10)):
        whisper, times, wrong = Whisper(size, threads=threads, window_s=window_s), [], []
        whisper.recognize(clips[0][1])
        for text, pcm in clips:
            begin = time.perf_counter()
            heard = whisper.recognize(pcm)
            times.append((time.perf_counter() - begin) * 1000)
            if plain(heard) != plain(text):
                wrong.append((text, heard))
        print(f"whisper {size} reading {window_s} s: median {np.median(times):5.0f} ms  worst {max(times):5.0f} ms  "
              f"word for word {len(clips) - len(wrong)} of {len(clips)}  looped and read again {whisper.retries}")
        for text, heard in wrong[:4]:
            print(f"    said {text!r}  heard {heard!r}")
        whisper.close()


def run(stage: str, threads: list[int], repeats: int) -> None:
    print(f"== {stage}, each alone, on {SHARED_CORES} ==\n{busy()}")
    stages = {"tts": probe_tts, "stt": probe_stt, "llm": probe_llm, "voices": lambda *_: compare_voices(), "windows": lambda *_: probe_windows(threads[0])}
    stages[stage](threads, repeats)
    print(busy())
