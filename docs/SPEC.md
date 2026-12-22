<!-- P16 spec, copied verbatim from learning/reports/Voice AI project based learning roadmap.md on 22 Dec 2026. docs/BRIEF.md overrides it where they differ. -->

> **Domain note.** The spec's later projects assume a dental clinic. This build's persona is the locksmith's line from docs/BRIEF.md.

### P16 · Bare-metal Voice Agent: a local cascaded agent in raw asyncio with a latency waterfall

*Phase 4 · 20-25 h (est.) · local models, $0 · source: systems notes Project 1, plus the speech notes' capstone per-turn trace*

**Goal.** A fully offline mic → VAD → STT → LLM → TTS → speaker agent that streams at every stage, supports barge-in and prints a per-turn latency waterfall. No framework, so you feel every queue and every cancellation.

**Concepts, explicit.** The asyncio event loop, tasks, bounded `asyncio.Queue` producer/consumer, cancellation and `CancelledError` hygiene, `TaskGroup`, timeouts; audio frames (20 ms at 16 kHz = 320 samples = 640 bytes PCM16), ring buffers, sample-rate conversion (16 k STT ↔ 24 k Kokoro); streaming STT vs batch; LLM token streaming plus sentence aggregation; chunked TTS playback; VAD thresholds; a half-duplex barge-in state machine (LISTENING → THINKING → SPEAKING → INTERRUPTED); monotonic clocks for timing.

**Concepts, implicit.** Blocking calls inside the event loop (faster-whisper and Kokoro are CPU/GPU-bound, so use `run_in_executor` or a thread/process pool); the GIL; backpressure when TTS produces faster than the speaker plays; audio device callbacks running on a non-asyncio thread (`loop.call_soon_threadsafe`); echo (the agent hearing itself) without AEC, which pushes you toward headphones or a speaker-gating rule.

**Prerequisites.** P3 (VAD and streaming chunks), P10 (streaming LLM and sentence chunker), P12 (faster-whisper), P15 (Kokoro streaming); a 2-3 h asyncio warm-up (write a bounded-queue producer/consumer, cancel a consumer mid-stream, observe what happens with an unbounded queue).

**Deliverables.** (1) A repo with `agent.py` under 600 LOC. (2) `latency.jsonl` with one record per turn: t_speech_end, t_vad_stop, t_eot_decision, t_stt_final, t_llm_first_token, t_first_sentence, t_tts_first_audio, t_playback_start (the speech notes' per-turn trace fields are folded in here). (3) A waterfall PNG and a p50/p95 table over 50 turns. (4) A 2-minute demo video including a barge-in. (5) A write-up of the three biggest latency wins and what each cost.

**Milestones.** M0 (2 h) asyncio drills. M1 (3 h) mic capture plus Silero VAD printing speech start/stop with timestamps. M2 (2 h) batch STT on VAD segments. M3 (4 h) streaming LLM + sentence splitter + Kokoro, played sequentially. M4 (4 h) pipeline all three as concurrent tasks joined by bounded queues; time-to-first-audio should drop visibly. M5 (3 h) barge-in: on VAD start while SPEAKING, cancel the LLM/TTS tasks, flush the playback buffer and record how much audio was heard. M6 (3 h) instrumentation, waterfall and the stereo-recording measurement. M7 (3 h) optimization pass: VAD stop secs 0.8 → 0.3-0.5, model sizes, warm-up calls, a prompt for short replies.

**Stack.** `sounddevice` (PortAudio), Silero VAD, faster-whisper (`small`/`distil` on GPU, `base`/`tiny` on CPU), Ollama (a 3-8B instruct model), Kokoro-82M (Piper as a CPU fallback, repo status permitting), `rich` or matplotlib for the waterfall.

**Datasets.** None; your own live turns (50+ for the latency table).

**Acceptance criteria.** [E] GPU or Apple Silicon: V2V p50 ≤ 1.5 s and p95 ≤ 2.5 s; CPU-only: p50 ≤ 3 s. These are anchored only to blog and self-reported numbers: one Apple Silicon guide (Whisper.cpp + Ollama + Kokoro) estimates STT 300-500 ms, LLM 1-2 s and TTS 200-500 ms for under 3 s total ([DEV](https://dev.to/xadenai/building-a-local-voice-ai-stack-whisper-ollama-kokoro-tts-on-apple-silicon-eo0)), and Vocalis self-reports about 0.61 s round trip in a single Reddit report; the researchers found no rigorous apples-to-apples local benchmark. [E] Agent audio stops ≤ 300 ms after user speech onset during SPEAKING in ≥ 9/10 trials (the speech notes' capstone uses the same 300 ms barge-in bar). [V] No event-loop stall over 50 ms (log `loop.time()` drift with a heartbeat task). [V] Clean shutdown with no orphaned tasks (assert `asyncio.all_tasks()` is empty).

**Compute and cost.** Your laptop (GPU or Apple Silicon helps); $0. Kokoro first audio is reported at about 28 ms on an RTX 5090 (vendor) and about 100 ms on an Apple M4 ("a signal, not a universal benchmark") ([GigaGPU](https://gigagpu.com/?p=1841); [dTelecom](https://blog.dtelecom.org/we-replaced-elevenlabs-with-kokoro-tts-on-an-m4-gpu-latency-fell-to-100-ms-and-tts-cost-nearly-68bcc3313cdd)).

**Resources.** [Python asyncio docs](https://docs.python.org/3/library/asyncio.html); [faster-whisper](https://github.com/SYSTRAN/faster-whisper); [Silero VAD](https://github.com/snakers4/silero-vad); [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M); [Ollama](https://ollama.com); [primer](https://voiceaiandvoiceagents.com/) (streaming at every stage, sentence aggregation, echo cancellation must run on the device).

**Stretch goals.** Streaming STT with partial hypotheses (whisper_streaming-style local agreement or SimulStreaming); Smart Turn v3 locally (8 MB, CPU); speculative LLM start on a partial transcript (or at VAD stop), cancelled if the user keeps talking; filler audio cached in RAM.

**Interview questions it prepares you for.** "Where does the time go in one turn?" "How do you measure V2V?" "Why stream every stage?" "What happens if a blocking call runs on the event loop?" "Explain backpressure in your pipeline." "Walk me through your barge-in state machine." "A bank wants the stack air-gapped or on-prem; what changes?" (compiled from Cohere, Mistral and Sarvam reports).
