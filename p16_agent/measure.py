"""The measurements: answer time, quotes and barge-in, each with an interval.

Why it exists in a voice agent: a demo shows one good call. These runs keep
every turn, the bad ones too, and can be stopped and continued.
"""
from __future__ import annotations

import asyncio
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from p16_agent import OUTPUT_DIR, SAMPLE_RATE_HZ, SEED, SHARED_CORES
from p16_agent.caller import clip, load_calls, prepare, voice_for, while_talking
from p16_agent.lockout import LockoutDialogue
from p16_agent.numbers import numbers_in
from p16_agent.probe import busy
from p16_agent.session import Config, Models, run_call
from p16_agent.trace import load_turns, save_turns
from p16_agent.voice import to_pcm16

BOOTSTRAPS = 4000
STOP_LIMIT_MS = 300
RESULTS = OUTPUT_DIR / "results"


def interval(groups: list[list[float]], statistic) -> tuple[float, float]:
    """95% interval. Whole calls are redrawn, because turns in one call are alike."""
    random = np.random.default_rng(SEED)
    draws = [statistic(np.concatenate([groups[i] for i in random.integers(0, len(groups), len(groups))])) for _ in range(BOOTSTRAPS)]
    return tuple(np.percentile(draws, (2.5, 97.5)))


def wilson(hits: int, total: int) -> tuple[float, float]:
    z, share = 1.96, hits / total
    middle, width = share + z * z / (2 * total), z * np.sqrt(share * (1 - share) / total + z * z / (4 * total * total))
    return (middle - width) / (1 + z * z / total), (middle + width) / (1 + z * z / total)


# ---- quotes ----------------------------------------------------------------------------------

def quote_right(turns: list[dict], truth: dict) -> bool:
    """The last price step the caller heard to the end has the right price and the right time, or rightly has no price."""
    quotes = [t for t in turns if t["step"] in ("quote", "no_price") and not t["interrupted"]]
    if not quotes:
        return False
    numbers = numbers_in(quotes[-1]["said"])
    prices = [v for unit, v in numbers if unit == "dollars"]
    return prices == ([] if truth["price"] is None else [truth["price"]]) and ("minutes", truth["callback"]) in numbers


def same_address(got: str | None, truth: str) -> bool:
    return (got or "").lower() == truth.lower()


def typed_call(call: dict) -> tuple[list[dict], object]:
    """The same call without sound: typed words in, fixed sentences out."""
    dialogue, text, turns = LockoutDialogue(call["hour"]), call["opening"], []
    while not dialogue.done and len(turns) < 10:
        step = dialogue.next(text)
        turns.append({"step": step.kind, "said": step.fixed, "interrupted": False, "urgent": step.urgent, "heard": text})
        text = call.get(step.kind, call["after"])
    return turns, dialogue.ticket


def quotes_typed(split: str) -> list[dict]:
    rows = []
    for call in load_calls(split):
        turns, ticket = typed_call(call)
        rows.append({"id": call["id"], "quote": quote_right(turns, call["truth"]), "address": same_address(ticket.address, call["truth"]["address"]),
                     "warned": ticket.warned, "place": ticket.place, "lock": ticket.lock})
    return rows


# ---- answer time -----------------------------------------------------------------------------

def paths(name: str) -> tuple[Path, Path]:
    return RESULTS / f"latency_{name}.jsonl", RESULTS / f"calls_{name}.jsonl"


def run_latency(name: str, split: str, config: Config, minutes: float = 2.4, limit: int | None = None) -> bool:
    """Run calls until the time is up. Finished calls are skipped, so repeating the command goes on. True when all are done."""
    turns_path, calls_path = paths(name)
    turns_path.parent.mkdir(parents=True, exist_ok=True)
    calls = load_calls(split)[:limit]
    finished = {row["call"] for row in load_turns(calls_path)}
    waiting = [c for c in calls if c["id"] not in finished]
    if not waiting:
        return True
    prepare(waiting)
    print(f"{name}: {len(waiting)} calls to go, on {SHARED_CORES}\n{asdict(config)}\nbefore: {busy()}", flush=True)
    models = Models(config)

    async def all_calls():
        begin = asyncio.get_running_loop().time()
        for call in waiting:
            if asyncio.get_running_loop().time() - begin > minutes * 60:
                return False
            load = busy()
            agent, _ = await run_call(call, models, config)
            _save_call(name, call, agent, load)
        return True
    done = asyncio.run(all_calls())
    models.close()
    print("after:", busy())
    return done


def _save_call(name: str, call: dict, agent, load: str) -> None:
    turns_path, calls_path = paths(name)
    ticket, turns = agent.dialogue.ticket, [asdict(t) for t in agent.turns]
    row = {"call": call["id"], "quote": quote_right(turns, call["truth"]), "address": same_address(ticket.address, call["truth"]["address"]),
           "warned": ticket.warned, "ticket": [ticket.address, ticket.place, ticket.lock], "turns": len(turns),
           "worst_stall_ms": round(agent.heartbeat.worst_ms, 1), "stalls": agent.heartbeat.stalls, "lost_frames": agent.line.lost,
           "latest_tick_ms": round(agent.line.latest_tick_s * 1000, 1), "deepest_queue": agent.line.deepest, "orphans": agent.orphans, "load": load}
    save_turns(turns_path, agent.turns, call["id"])
    with open(calls_path, "a") as handle:
        handle.write(json.dumps(row) + "\n")
    answers = " ".join(f"{t.answer_ms:.0f}" if t.answer_ms else "none" for t in agent.turns)
    print(f"{call['id']}  quote {'right' if row['quote'] else 'WRONG'}  worst stall {row['worst_stall_ms']:.0f} ms  answers in ms: {answers}", flush=True)


def summary(name: str) -> dict:
    turns_path, calls_path = paths(name)
    turns, calls = load_turns(turns_path), load_turns(calls_path)
    timed = [t for t in turns if t["answer_ms"]]
    groups = [[t["answer_ms"] for t in timed if t["call"] == c["call"]] for c in calls]
    groups = [g for g in groups if g]
    flat = np.concatenate(groups)
    out = {"calls": len(calls), "turns": len(flat), "no_answer": len(turns) - len(timed), "p50": float(np.median(flat)), "p95": float(np.percentile(flat, 95)),
           "p50_ci": interval(groups, np.median), "p95_ci": interval(groups, lambda x: np.percentile(x, 95)),
           "quotes": sum(c["quote"] for c in calls), "addresses": sum(c["address"] for c in calls),
           "fixed": sum(t["used_fixed"] for t in turns), "wasted": sum(t["wasted_starts"] for t in turns),
           "worst_stall_ms": max(c["worst_stall_ms"] for c in calls), "stalls": sum(len(c["stalls"]) for c in calls),
           "lost_frames": sum(c["lost_frames"] for c in calls), "orphans": sum(len(c["orphans"]) for c in calls)}
    fillers = [(t["t_filler_start"] - t["t_speech_end"]) * 1000 for t in timed if t["t_filler_start"]]
    return out | ({"filler_p50": float(np.median(fillers)), "fillers": len(fillers)} if fillers else {})


def print_summary(name: str) -> dict:
    s = summary(name)
    low, high = wilson(s["quotes"], s["calls"])
    print(f"\n== {name}: last word to first audible answer, {s['turns']} turns in {s['calls']} calls, on {SHARED_CORES} ==")
    print(f"p50 {s['p50']:6.0f} ms  (95% interval {s['p50_ci'][0]:.0f} to {s['p50_ci'][1]:.0f})")
    print(f"p95 {s['p95']:6.0f} ms  (95% interval {s['p95_ci'][0]:.0f} to {s['p95_ci'][1]:.0f})")
    if "filler_p50" in s:
        print(f"with a ready-made sentence: it starts at p50 {s['filler_p50']:.0f} ms, in {s['fillers']} turns. The times above are for the real answer after it")
    print(f"quotes right {s['quotes']} of {s['calls']} (95% interval {low:.0%} to {high:.0%}), addresses right {s['addresses']} of {s['calls']}")
    print(f"fixed sentence used in {s['fixed']} turns, early work thrown away {s['wasted']} times, turns without an answer {s['no_answer']}")
    print(f"event loop: worst delay {s['worst_stall_ms']:.0f} ms, {s['stalls']} over 50 ms. Lost frames {s['lost_frames']}, tasks left over {s['orphans']}")
    return s


def print_steps(names: list[str]) -> None:
    """Add one change at a time. The gain is the median over the same turns of the same calls."""
    runs = [{(t["call"], t["step"]): t["answer_ms"] for t in load_turns(paths(n)[0]) if t["answer_ms"]} for n in names]
    print(f"one change at a time, dev calls, on {SHARED_CORES}\n{'step':<24}{'turns':>6}{'p50 ms':>9}{'p95 ms':>9}{'change on the same turns':>27}")
    for i, (name, run) in enumerate(zip(names, runs)):
        values, gain = list(run.values()), ""
        if i:
            pairs = [run[k] - runs[i - 1][k] for k in run if k in runs[i - 1]]
            low, high = interval([[p] for p in pairs], np.median)
            gain = f"{np.median(pairs):+.0f} ({low:+.0f} to {high:+.0f})"
        print(f"{name:<24}{len(values):>6}{np.median(values):>9.0f}{np.percentile(values, 95):>9.0f}{gain:>27}")


# ---- barge-in --------------------------------------------------------------------------------

def cough(random) -> bytes:
    """A 150 ms burst of noise that dies away."""
    n = int(0.15 * SAMPLE_RATE_HZ)
    return to_pcm16(random.normal(0, 0.15, n) * np.exp(-np.arange(n) / (n / 4)))


def one_breath(call: dict) -> dict:
    """The same call with everything in the first sentence, so the first answer is the quote."""
    truth = call["truth"]
    return call | {"opening": f"I'm locked out of my {truth['place']} at {truth['address']}. It's a {truth['lock']}."}


def run_barge(trials: int, quiet_trials: int, config: Config, split: str = "test", minutes: float = 2.4, name: str = "barge") -> list[dict]:
    """The caller talks over the quote at a random moment while it is audible. Then sounds that should not stop the agent."""
    path = RESULTS / f"{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = load_turns(path)
    calls = [one_breath(c) for c in load_calls(split) if c["truth"]["price"]]
    prepare(calls)
    noises = [clip("Mm-hmm.", voice_for("t01")), clip("Okay.", voice_for("t02")), cough(np.random.default_rng(SEED))]
    models = Models(config)

    async def go():
        begin = asyncio.get_running_loop().time()
        for i in range(len(rows), trials + quiet_trials):
            if asyncio.get_running_loop().time() - begin > minutes * 60:
                return
            row = await _barge_trial(i, i >= trials, calls[i % len(calls)], noises[i % len(noises)], ("mm-hmm", "okay", "cough")[i % 3], models, config)
            rows.append(row)
            with open(path, "a") as handle:
                handle.write(json.dumps(row) + "\n")
            print(row, flush=True)
    asyncio.run(go())
    models.close()
    return rows


async def _barge_trial(i: int, quiet: bool, call: dict, noise: bytes, noise_name: str, models: Models, config: Config) -> dict:
    after_s = float(np.random.default_rng([SEED, i]).uniform(0.3, 2.5))
    seen = {}

    async def make_noise(line):
        seen["over_sound"] = await while_talking(line, after_s)
        line.say(noise)

    def on_event(kind, data):
        if kind == "speaking" and quiet and "noise" not in seen:
            seen["noise"] = asyncio.get_running_loop().create_task(make_noise(seen["agent"].line))
        if kind in ("answered", "turn") and (quiet or data.interrupted):
            seen["agent"].line.hang_up()
    agent_ready = lambda agent: seen.__setitem__("agent", agent)
    agent, caller = await run_call(call, models, config, None if quiet else after_s, on_event, agent_ready, over_sound=True)
    if quiet and "noise" in seen:
        seen["noise"].cancel()
    row = {"trial": i, "kind": noise_name if quiet else "interrupt", "after_s": round(after_s, 2), "stopped": bool(agent.barge_ins),
           "over_sound": seen.get("over_sound", False) if quiet else bool(caller.interruptions)}
    if agent.barge_ins and not quiet:
        first, began = agent.barge_ins[0], caller.interruptions[0]
        row |= {"stop_ms": round((first["last_sound"] - began) * 1000, 1), "noticed_ms": round((first["noticed"] - began) * 1000, 1),
                "dropped_ms": first["dropped_ms"], "heard_share": agent.turns[-1].extra.get("heard_share")}
    return row


def talking(rows: list[dict]) -> list[dict]:
    """Trials where the agent was making sound when the caller began. In the others it was already silent, so there was nothing to stop."""
    return [r for r in rows if r["kind"] == "interrupt" and (not r["stopped"] or r["stop_ms"] > 0)]


def print_barge(rows: list[dict]) -> None:
    every, quiet = [r for r in rows if r["kind"] == "interrupt"], [r for r in rows if r["kind"] != "interrupt"]
    real = talking(rows)
    times = [r["stop_ms"] for r in real if r["stopped"]]
    good = sum(t <= STOP_LIMIT_MS for t in times)
    low, high = wilson(good, len(real))
    print(f"\n== barge-in: caller's first sound to the agent's last, {len(every)} trials, on {SHARED_CORES} ==")
    print(f"{len(every) - len(real)} trials left out: the agent was in a pause or had just finished when the caller began, so there was no sound to stop")
    print(f"quiet within {STOP_LIMIT_MS} ms in {good} of the other {len(real)} (95% interval {low:.0%} to {high:.0%}), median {np.median(times):.0f} ms, worst {max(times):.0f} ms, never stopped {len(real) - len(times)}")
    print(f"typical share of the wait: noticing it took a median of {np.median([r['noticed_ms'] for r in real if r['stopped']]):.0f} ms")
    for name in sorted({r["kind"] for r in quiet}):
        group = [r for r in quiet if r["kind"] == name]
        print(f"should not stop the agent: {name:<7} stopped it {sum(r['stopped'] for r in group)} of {len(group)}")
