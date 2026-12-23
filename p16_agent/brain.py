"""The language model: turns one decided step into one short spoken sentence.

What it is: Qwen2.5-0.5B at 4 bits in llama.cpp, streaming tokens from a
worker thread into the event loop, cut into pieces as soon as they are ready.
Why it exists in a voice agent: the words can start before the reply is
finished. The model never chooses a price. Code hands it the facts, and
lockout.py checks what comes back. P10 is where the model file and the
sentence chunker come from.
"""
from __future__ import annotations

import asyncio
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import AsyncIterator

from p10_clinicbrain.chunker import SentenceChunker
from p10_clinicbrain.prompts import render
from p16_agent import GGUF_PATH, SEED

CONTEXT_TOKENS = 1024
MAX_NEW_TOKENS = 48
MIN_CLAUSE_WORDS = 3
CLAUSE_END = re.compile(r"[,;:]\s")
DONE = object()

SYSTEM = ("You answer the phone for a locksmith. You get a task and maybe some facts. Say it to the caller in one short, "
          "friendly sentence. Use the exact numbers from the facts and no others.")
SHOTS = (
    ("Task: ask for the address.", "What address are you at?"),
    ("Task: ask what is locked: a car, a home or a business.", "Is it your car, your home, or a business?"),
    ("Task: ask what kind of lock it is. Choices: standard, deadbolt, smart lock.", "Is it a standard lock, a deadbolt, or a smart lock?"),
    ("Task: give the price and the callback time. Facts: price 70 dollars, callback within 25 minutes.",
     "That will be 70 dollars, and the locksmith will call you back within 25 minutes."),
    ("Task: say the locksmith will give the price on the callback. Facts: callback within 25 minutes.",
     "I don't have a price for that one, but the locksmith will call you back within 25 minutes and give it to you."),
    ("Task: confirm the address and say goodbye. Facts: address 19 Rowan Close.", "Thanks, we have you at 19 Rowan Close. Goodbye."),
)


class PieceChunker:
    """Sentences, except that the first piece may end at a comma so speech can start sooner."""

    def __init__(self, first_piece: str = "clause"):
        self.sentences, self.want_clause = SentenceChunker(), first_piece == "clause"

    # [S9] The first clause is enough to start talking.
    def push(self, token: str) -> list[str]:
        out = self.sentences.push(token)
        if out:
            self.want_clause = False
            return out
        if self.want_clause:
            for match in CLAUSE_END.finditer(self.sentences.buffer):
                clause = self.sentences.buffer[:match.end()].strip()
                if len(clause.split()) >= MIN_CLAUSE_WORDS:
                    self.sentences.buffer, self.want_clause = self.sentences.buffer[match.end():], False
                    return [clause]
        return []

    def flush(self) -> list[str]:
        rest = self.sentences.flush()
        return [rest] if rest else []


class Qwen:
    def __init__(self, threads: int = 4, first_piece: str = "clause"):
        import llama_cpp

        self.model = llama_cpp.Llama(str(GGUF_PATH), n_ctx=CONTEXT_TOKENS, n_threads=threads, n_threads_batch=threads,
                                     seed=SEED, verbose=False)
        self.first_piece = first_piece
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="brain")
        self.first_token_at = 0.0

    @staticmethod
    def prompt(task: str) -> str:
        messages = [{"role": "system", "content": SYSTEM}]
        for asked, said in SHOTS:
            messages += [{"role": "user", "content": asked}, {"role": "assistant", "content": said}]
        return render(messages + [{"role": "user", "content": task}])

    def _generate(self, task: str, stop: threading.Event, emit) -> None:
        """Runs in the worker thread. Checks the stop flag between tokens."""
        try:
            for chunk in self.model.create_completion(self.prompt(task), max_tokens=MAX_NEW_TOKENS, temperature=0.0,
                                                      stop=["<|im_end|>", "\n"], stream=True):
                if stop.is_set():
                    break
                emit((time.monotonic(), chunk["choices"][0]["text"]))
        except Exception as error:                      # hand it to the event loop, which decides
            emit(error)
        finally:
            emit(DONE)

    # [S8] From a blocking loop in a thread to an async stream of pieces.
    async def reply(self, task: str) -> AsyncIterator[str]:
        loop, tokens, stop = asyncio.get_running_loop(), asyncio.Queue(), threading.Event()
        self.first_token_at = 0.0
        self.pool.submit(self._generate, task, stop, lambda item: loop.call_soon_threadsafe(tokens.put_nowait, item))
        chunker = PieceChunker(self.first_piece)
        try:
            while (item := await tokens.get()) is not DONE:
                if isinstance(item, Exception):
                    raise item
                at, text = item
                if text and not self.first_token_at:
                    self.first_token_at = at
                for piece in chunker.push(text):
                    yield piece
            for piece in chunker.flush():
                yield piece
        finally:
            stop.set()

    def close(self) -> None:
        self.pool.shutdown(wait=True, cancel_futures=True)
