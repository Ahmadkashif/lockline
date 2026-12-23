# Third-party material

The code and docs in this repo are MIT-licensed (see `LICENSE`). No model or dataset is committed.

**Models, downloaded at build time by `./vl -m p16_agent fetch` or taken from earlier builds**

| Model | Source | Licence |
|---|---|---|
| faster-whisper `base.en` and `tiny.en`, converted by Systran from OpenAI's Whisper | `Systran/faster-whisper-base.en`, `Systran/faster-whisper-tiny.en` on Hugging Face | MIT |
| Kokoro-82M by hexgrad, ONNX version, with its voices | `onnx-community/Kokoro-82M-v1.0-ONNX` on Hugging Face | Apache-2.0 |
| Qwen2.5-0.5B-Instruct by the Qwen team, 4-bit file made in P10 | `Qwen/Qwen2.5-0.5B-Instruct` on Hugging Face | Apache-2.0 |
| Silero VAD, from its Python package | `snakers4/silero-vad` | MIT |

**Used at run time, not distributed here**

`espeakng-loader` carries the espeak-ng library, which is GPL-3.0. It is an installed dependency that turns text into phonemes. No espeak-ng code or data is in this repo.

**Audio in this repo and in the deck**

`p16_agent/outputs/demo_call.wav` and the deck's sound files are synthetic speech made with Kokoro voices. No real person was recorded.

## Telemetry in onnxruntime

The shared environment has onnxruntime 1.31.1, which includes a client for Microsoft's telemetry collector and keeps a device ID and an event queue in `~/.cache/Microsoft/DeveloperTools/.onnxruntime/`. `./vl` sets `ORT_DISABLE_TELEMETRY=1`, so any run here that loads onnxruntime, directly or through another library, leaves it off. In a test with a fresh cache folder, that setting stopped it writing either file. Runs made before 24 December 2026 did not have it set.
