"""Speech to text: faster-whisper on one finished piece of speech.

What it is: Whisper in CTranslate2 with 8-bit weights, run in a worker thread
so the event loop stays free.
Why it exists in a voice agent: the brain reads text. Whisper is a batch
model: it hears a whole segment at once, so the only way to hide its time is
to start it early. P12 builds speech to text in depth.
"""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from p16_agent import MODEL_DIR, SAMPLE_RATE_HZ

HINT = "Locksmith call. Address, house number, street, deadbolt, smart lock, transponder key."


FULL_WINDOW_S = 30
FRAMES_PER_S = 100                      # one mel frame every 10 ms
QUIET_AFTER_S = 1.0                     # silence kept after the speech, so Whisper knows it is over
MAX_TOKENS = 60
MOST_WORDS_PER_S = 6                    # nobody talks faster, so more words means Whisper is looping


def looping(text: str, seconds: float) -> bool:
    """Whisper sometimes repeats itself on a short window: "It it it it"."""
    words = [w.strip(".,!?").lower() for w in text.split()]
    return len(words) > 3 + MOST_WORDS_PER_S * seconds or any(a == b for a, b in zip(words, words[1:]))


class Whisper:
    def __init__(self, size: str = "base.en", threads: int = 4, hint: bool = True, window_s: int = FULL_WINDOW_S):
        from faster_whisper import WhisperModel
        from faster_whisper.tokenizer import Tokenizer

        self.model = WhisperModel(str(MODEL_DIR / f"whisper-{size}"), device="cpu", compute_type="int8", cpu_threads=threads)
        self.hint, self.window_s, self.retries = HINT if hint else None, window_s, 0
        tokenizer = Tokenizer(self.model.hf_tokenizer, multilingual=False)
        self.tokenizer = tokenizer
        self.start = self.model.get_prompt(tokenizer, tokenizer.encode(" " + HINT) if hint else [], without_timestamps=True)
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="stt")

    def recognize(self, pcm: bytes) -> str:
        """16 kHz PCM to text. Blocks the calling thread."""
        audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        if len(audio) / SAMPLE_RATE_HZ + QUIET_AFTER_S <= self.window_s < FULL_WINDOW_S:
            text = self._short_window(audio)
            if not looping(text, len(audio) / SAMPLE_RATE_HZ):
                return text
            self.retries += 1                       # rare, slow and right beats fast and wrong
        segments, _ = self.model.transcribe(audio, language="en", beam_size=1, temperature=0.0, initial_prompt=self.hint,
                                            condition_on_previous_text=False, without_timestamps=True)
        return " ".join(s.text.strip() for s in segments).strip()

    # [S16] Whisper pads every clip to 30 s and reads all of it. A 3 s answer does not need 27 s of silence.
    def _short_window(self, audio: np.ndarray) -> str:
        padded = np.pad(audio, (0, self.window_s * SAMPLE_RATE_HZ - len(audio)))
        mel = self.model.feature_extractor(padded)[:, :self.window_s * FRAMES_PER_S]
        result = self.model.model.generate(self.model.encode(mel), [self.start], beam_size=1, max_length=len(self.start) + MAX_TOKENS,
                                           suppress_blank=True)[0]
        return self.tokenizer.decode(result.sequences_ids[0]).strip()

    async def transcribe(self, pcm: bytes) -> str:
        return await asyncio.get_running_loop().run_in_executor(self.pool, self.recognize, pcm)

    def close(self) -> None:
        self.pool.shutdown(wait=True, cancel_futures=True)
