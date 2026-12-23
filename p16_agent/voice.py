"""Text to speech: words to phonemes to sound, in pieces that can be stopped.

What it is: espeak-ng turns English into phonemes and Kokoro-82M turns those
into 24 kHz audio. The silence Kokoro puts before the first sound is cut.
Why it exists in a voice agent: this is the slowest stage on a CPU, and the
one a barge-in has to stop. P15 builds a voice from scratch. The phoneme
table is adapted from pagecheck (P13).
"""
from __future__ import annotations

import asyncio
import ctypes
import json
import re
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
import soxr

from p16_agent import AGENT_VOICE, KOKORO_DIR, MODEL_DIR, SAMPLE_RATE_HZ, VOICE_RATE_HZ

STYLE_SIZE = 256
MAX_PHONEMES = 480                      # Kokoro's limit is 510 symbols
ESPEAK_IPA_WITH_TIES = (ord("^") << 8) | 0x80 | 0x02
ESPEAK_UTF8, ESPEAK_RETRIEVAL = 1, 1
AUDIBLE = 0.01                          # of full scale: about -40 dBFS
KEEP_BEFORE_MS = 20                     # left in front of the first sound, so it does not click
MODELS = {"full": KOKORO_DIR / "onnx" / "model.onnx", "8bit": MODEL_DIR / "kokoro-8bit.onnx"}

# espeak writes some sounds with several symbols where Kokoro was trained on one.
TO_KOKORO = (
    ("a^ɪ", "I"), ("a^ʊ", "W"), ("d^ʒ", "ʤ"), ("e^ɪ", "A"), ("t^ʃ", "ʧ"), ("ɔ^ɪ", "Y"), ("o^ʊ", "O"), ("ə^ʊ", "Q"),
    ("ə^l", "ᵊl"), ("ʔn̩", "tᵊn"), ("ʔ", "t"), ("ʲ", ""), ("ɚ", "əɹ"), ("ɜːɹ", "ɜɹ"), ("ɜː", "ɜɹ"), ("ɪə", "iə"),
    ("r", "ɹ"), ("x", "k"), ("ç", "k"), ("ɐ", "ə"), ("ɬ", "l"), ("̃", ""), ("ɾ", "T"), ("ː", ""), ("^", ""), ("ɹɹ", "ɹ"),
)
PUNCTUATION = re.compile(r"([,.?!;:]+)\s*")


@lru_cache(maxsize=1)
def _espeak():
    import espeakng_loader

    library = ctypes.CDLL(espeakng_loader.get_library_path())
    library.espeak_TextToPhonemes.restype = ctypes.c_char_p
    library.espeak_TextToPhonemes.argtypes = [ctypes.POINTER(ctypes.c_char_p), ctypes.c_int, ctypes.c_int]
    if library.espeak_Initialize(ESPEAK_RETRIEVAL, 0, espeakng_loader.get_data_path().encode(), 0) < 0:
        raise RuntimeError("espeak-ng did not start")
    library.espeak_SetVoiceByName(b"en-us")
    return library


def _sounds(text: str) -> str:
    library, pointer, parts = _espeak(), ctypes.c_char_p(text.encode()), []
    while pointer.value:
        parts.append(library.espeak_TextToPhonemes(ctypes.byref(pointer), ESPEAK_UTF8, ESPEAK_IPA_WITH_TIES).decode())
    return " ".join(parts)


@lru_cache(maxsize=2048)
def phonemes(text: str) -> str:
    """English to Kokoro's symbols. Punctuation is kept, because it carries the pauses."""
    out = []
    for i, piece in enumerate(PUNCTUATION.split(text.strip())):
        if i % 2:
            out.append(piece[0] + " ")
        elif piece.strip():
            sounds = _sounds(piece)
            for old, new in TO_KOKORO:
                sounds = sounds.replace(old, new)
            out.append(re.sub(r"(\S)̩", r"ᵊ\1", sounds).strip())
    return "".join(out).strip()


def first_sound(audio: np.ndarray) -> int:
    """Index of the first audible sample, or the length if there is none."""
    loud = np.abs(audio) > AUDIBLE
    return int(loud.argmax()) if loud.any() else len(audio)


def last_sound(audio: np.ndarray) -> int:
    """Index just after the last audible sample."""
    return len(audio) - first_sound(audio[::-1])


# [S11] Kokoro starts every clip with about a third of a second of nothing. Cut it.
def trim_start(audio: np.ndarray, rate_hz: int) -> np.ndarray:
    return audio[max(0, first_sound(audio) - rate_hz * KEEP_BEFORE_MS // 1000):]


def to_pcm16(audio: np.ndarray) -> bytes:
    return (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()


class Kokoro:
    """One model, one worker thread. speak() can be cancelled in the middle of a run."""

    def __init__(self, voice: str = AGENT_VOICE, model: str = "full", threads: int = 4, trim: bool = True, speed: float = 1.0):
        import onnxruntime

        self._ort = onnxruntime
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads, options.inter_op_num_threads = threads, 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")     # idle threads must not burn shared cores
        self.session = onnxruntime.InferenceSession(str(MODELS[model]), options, providers=["CPUExecutionProvider"])
        self.symbols = json.loads((KOKORO_DIR / "tokenizer.json").read_text())["model"]["vocab"]
        self.style = np.fromfile(MODEL_DIR / "voices" / f"{voice}.bin", dtype=np.float32).reshape(-1, 1, STYLE_SIZE)
        self.trim, self.speed = trim, speed
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="voice")

    def synthesize(self, text: str, run_options=None) -> np.ndarray:
        """Text to 24 kHz float audio. Blocks the calling thread."""
        ids = [self.symbols[c] for c in phonemes(text) if c in self.symbols][:MAX_PHONEMES]
        feed = {"input_ids": np.array([[0, *ids, 0]], dtype=np.int64), "style": self.style[len(ids)],
                "speed": np.array([self.speed], dtype=np.float32)}
        return self.session.run(None, feed, run_options)[0].ravel()

    def _line_audio(self, text: str, run_options) -> bytes:
        audio = self.synthesize(text, run_options)
        if self.trim:
            audio = trim_start(audio, VOICE_RATE_HZ)
        return to_pcm16(soxr.resample(audio, VOICE_RATE_HZ, SAMPLE_RATE_HZ))

    # [S12] A thread can't be cancelled, so tell the model itself to stop.
    async def speak(self, text: str) -> bytes:
        """Text to 16 kHz PCM. Cancelling this coroutine stops the run inside onnxruntime."""
        options = self._ort.RunOptions()
        work = asyncio.get_running_loop().run_in_executor(self.pool, self._line_audio, text, options)
        try:
            return await asyncio.shield(work)
        except asyncio.CancelledError:
            options.terminate = True
            work.add_done_callback(lambda done: done.cancelled() or done.exception())     # read the error, so asyncio does not warn
            raise

    def close(self) -> None:
        self.pool.shutdown(wait=True, cancel_futures=True)
