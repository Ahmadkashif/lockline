"""P16 Bare-metal Voice Agent: a locksmith's phone line in raw asyncio.

What it is: caller audio goes in, a spoken answer comes out, and every stage
in between streams. No framework, so every queue and every cancellation is
in agent.py where you can read it.

Why it exists in a voice agent: this is the whole loop. Earlier builds made
one part each. Here the parts compete for the same CPU and the same second.
"""
from pathlib import Path

SAMPLE_RATE_HZ = 16_000                 # what the line, the detector and Whisper use
VOICE_RATE_HZ = 24_000                  # what Kokoro makes
FRAME_MS = 20
FRAME_SAMPLES = SAMPLE_RATE_HZ * FRAME_MS // 1000      # 320 samples
FRAME_BYTES = FRAME_SAMPLES * 2                        # 640 bytes of 16-bit audio

PACKAGE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PACKAGE_DIR / "outputs"
CALLS_DIR = PACKAGE_DIR / "calls"
DATA_DIR = PACKAGE_DIR.parent / "data"
MODEL_DIR = DATA_DIR / "p16_models"
CALLER_AUDIO_DIR = DATA_DIR / "p16_audio"              # synthetic callers, rebuilt from calls/*.jsonl
KOKORO_DIR = DATA_DIR / "kokoro_onnx"                  # P5's download, read-only
GGUF_PATH = DATA_DIR / "nightdesk" / "gguf" / "prompt-q4.gguf"     # P10's file, read-only

SEED = 16
AGENT_VOICE = "af_heart"
CALLER_VOICES = ("am_michael", "af_bella", "am_puck")
SHARED_CORES = "8 logical CPUs that share physical cores with other work"
