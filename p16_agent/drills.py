"""Four small asyncio exercises: the ideas agent.py is made of, one at a time.

Why it exists in a voice agent: each drill is a bug you will meet later. A
queue without a limit, a cancelled task that never cleans up, and a blocking
call are all invisible until a caller interrupts.
"""
from __future__ import annotations

import asyncio
import time

from p16_agent.trace import Heartbeat

MADE_EVERY_S, PLAYED_EVERY_S, PIECES = 0.02, 0.1, 20


async def _fill_and_drain(limit: int) -> tuple[int, float]:
    """A fast voice and a slow speaker. Returns the deepest queue and how old the last piece was when played."""
    queue, deepest, waits = asyncio.Queue(limit), 0, []

    async def stamped():
        for i in range(PIECES):
            await asyncio.sleep(MADE_EVERY_S)
            await queue.put((i, time.monotonic()))
        await queue.put(None)

    async def player():
        nonlocal deepest
        while (item := await queue.get()) is not None:
            waits.append(time.monotonic() - item[1])
            deepest = max(deepest, queue.qsize())
            await asyncio.sleep(PLAYED_EVERY_S)
    async with asyncio.TaskGroup() as group:
        group.create_task(stamped())
        group.create_task(player())
    return deepest, max(waits)


async def drill_queue() -> None:
    """A bounded queue makes the fast side wait."""
    deepest, oldest = await _fill_and_drain(2)
    print(f"limit 2:  deepest queue {deepest}, oldest piece waited {oldest:.2f} s. put() waits, so the voice slows to the speaker's pace")


async def drill_unbounded() -> None:
    """Without a limit nothing waits, and the sound gets old."""
    deepest, oldest = await _fill_and_drain(0)
    print(f"no limit: deepest queue {deepest}, oldest piece waited {oldest:.2f} s. After an interruption all of that is stale")


async def drill_cancel() -> None:
    """Cancelling asks. Awaiting afterwards is how you know it is over."""
    log = []

    async def speaker():
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            log.append("cancelled")
            await asyncio.sleep(0.05)               # cleaning up takes time too
            log.append("cleaned up")
            raise                                   # swallowing this would make the task look finished
    task = asyncio.create_task(speaker())
    await asyncio.sleep(0.01)
    task.cancel()
    log.append(f"right after cancel(): done is {task.done()}")
    await asyncio.gather(task, return_exceptions=True)
    log.append(f"after awaiting it: done is {task.done()}, cancelled is {task.cancelled()}")
    print("cancel:   " + "; ".join(log))


async def drill_blocking() -> None:
    """The same 300 ms of work, on the loop and in a thread."""
    for name in ("on the loop", "in a thread"):
        heart = Heartbeat()
        beat = asyncio.create_task(heart.run())
        await asyncio.sleep(0.05)
        if name == "on the loop":
            time.sleep(0.3)
        else:
            await asyncio.get_running_loop().run_in_executor(None, time.sleep, 0.3)
        await asyncio.sleep(0.05)
        beat.cancel()
        print(f"blocking: 300 ms of work {name}: every other task froze for {heart.worst_ms:.0f} ms")


DRILLS = {"queue": drill_queue, "unbounded": drill_unbounded, "cancel": drill_cancel, "blocking": drill_blocking}


def run(which: list[str]) -> None:
    for name in which or DRILLS:
        asyncio.run(DRILLS[name]())
