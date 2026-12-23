# Lockline build plan (P16 Bare-metal Voice Agent)

Written 23 Dec 2026, before any code. Built since: README.md has the results. Status: approved on 23 Dec, with the 8-bit Kokoro and a separate line for fixed filler sentences.

Figures marked **measured** come from a short probe on 23 Dec or from an earlier build's saved output. Figures marked **estimate** are to be replaced by real runs. All speed figures are from 8 logical CPUs that share physical cores with other work.

## The short version

- Raw asyncio. No framework. Five stages joined by bounded queues: ears, speech to text, brain, voice, speaker.
- Speech to text: faster-whisper `base.en`, with `tiny.en` as the faster choice.
- Model: Qwen2.5-0.5B-Instruct Q4_K_M, the plain one from P10 (`prompt-q4.gguf`), not the clinic fine-tune.
- Voice: Kokoro-82M through the installed `onnxruntime`.
- Prices and callback times come from code. The model only words the sentence, and a check blocks any number that code did not supply.
- Headline: time from the caller's last word to the agent's first audible sound, p50 and p95 over 50 turns.
- **The main risk is the voice.** Kokoro may be too slow here for the 3 s target. It is measured first, before the pipeline is built.

## a. Scope

**The customer changes from the brief**

- The agent answers a solo locksmith's line. It asks for the address, what is locked (car, home or business) and the lock type.
- It quotes from a mock price table and says when the locksmith will call back.
- Every name, street and price is invented. Phone numbers are 555-01xx only. No real company is named.

**One call**

1. The caller speaks. Code picks out the address, what is locked and the lock type from the transcript.
2. Code decides the next step: ask for one missing detail, quote, or close.
3. The model gets that step and its facts, and streams one short sentence.
4. The check compares every number in the sentence with the facts. If one doesn't match, a fixed sentence is spoken.

A 0.5B model can't be trusted with prices. P10 measured how often a model this size goes wrong, so the numbers stay in code.

**Price table.** Three kinds of place and three kinds of lock, a night fee, and a callback time. Some combinations are not listed on purpose. There the agent says the locksmith will give the price on the callback.

**One safety rule.** If a child or a pet is locked in a car, the agent first says to hang up and call 911. This is in code.

**From the spec:** streaming at every stage, barge-in, the four-state machine, the latency log and waterfall, 50 turns, heartbeat, clean shutdown, the optimization pass, the asyncio drills.

**Left out or changed**

| Spec | Here | Why |
|---|---|---|
| Live microphone turns | A simulated caller, in real time, through the same input interface | No microphone during the build. `--live` is written for the owner |
| Demo video | A stereo WAV (caller left, agent right) and a recording script | Same reason |
| Ollama | llama.cpp in the same process | Not allowed on this machine, and one less hop |
| Streaming speech to text | Batch on each segment, started early | Partial transcripts are a stretch goal |
| Echo cancellation | Not built. An echo fault shows the problem | Headphones for `--live` |

P12 (namecatch) builds speech to text and P15 (hostvoice) builds the voice from scratch. Neither exists yet, so this build uses the libraries, and the deck says so.

## b. Files and modules

```
p16_agent/
  __init__.py       constants with units, paths, seeds
  __main__.py       argparse CLI
  agent.py          the pipeline, queues, states and cancellation. Under 600 lines
  stages.py         the stage interfaces P17 and P18 reuse
  audio_io.py       input and output: simulated line, stereo recorder, sounddevice
  ears.py           P3 detector or Silero, end-of-turn rule
  stt.py            faster-whisper in a worker thread
  brain.py          llama.cpp streaming with a stop flag, uses P10's SentenceChunker and render
  voice.py          phonemes, Kokoro, silence trimming, stoppable runs
  trace.py          per-turn record, latency.jsonl, heartbeat
  lockout.py        slots, price table, next step, number check
  caller.py         scripted caller: answers the question it heard, or interrupts
  calls/            dev.jsonl and test.jsonl
  measure.py        latency, quotes, barge-in, intervals
  waterfall.py      plots
  drills.py         the asyncio exercises
  demo.py           the 2-minute call
  tests/            pytest suite
  outputs/          real stdout, latency.jsonl, plots
```

**Stage interfaces**, kept free of locksmith words so P17 and P18 can reuse them:

```python
class AudioIn(Protocol):    def frames(self) -> AsyncIterator[Frame]: ...            # 20 ms, 16 kHz, 640 bytes
class Ears(Protocol):       def push(self, frame: Frame) -> list[SpeechEvent]: ...
class Transcriber(Protocol): async def transcribe(self, audio) -> Transcript: ...
class Brain(Protocol):      def reply(self, turn: Turn) -> AsyncIterator[str]: ...    # sentences
class Voice(Protocol):      def speak(self, text: str) -> AsyncIterator[bytes]: ...
class AudioOut(Protocol):   async def play(self, pcm: bytes) -> None: ...; def flush(self) -> int: ...  # samples not heard
```

`agent.py` takes these six objects. It imports no model and no locksmith code.

**What is imported from earlier builds, read-only**

- P3: `EnergyVAD`, `AGENT_PROFILE`.
- P10: `SentenceChunker`, `render`, and the GGUF file. `LlamaPolicy` is not used: it has the clinic's system prompt built in, and it can't be stopped in the middle of a reply.

## c. CLI

All commands run as `./vl -m p16_agent <subcommand>`.

| Subcommand | Flags |
|---|---|
| `demo` | `--no-audio --save call.wav --inject` |
| `call` | `--id --config baseline/tuned --inject --save` (one scripted call) |
| `drills` | `--which queue/cancel/unbounded/blocking` |
| `probe` | `--stage stt/llm/tts --threads --repeats` |
| `latency` | `--turns 50 --config --shard i/n --resume` |
| `quotes` | `--split dev/test --text-only` |
| `barge` | `--trials 30 --onset-ms --quiet-trials 10` |
| `waterfall` | `--a --b` (two saved runs) |
| `live` | `--input --output --headphones` (for the owner) |
| `fetch` | (downloads, with sizes and hashes) |

**Shared knobs:** `--vad ours/silero --stop-ms --stt base.en/tiny.en --early-stt on/off --streaming on/off --queue-size --first-piece sentence/clause --trim-silence on/off --voice --threads-stt --threads-llm --threads-tts --seed`

**Fault injections** (`--inject`)

| Name | What breaks | What shows it, or guards it |
|---|---|---|
| `blocking-call` | Speech to text runs on the event loop | Heartbeat reports the stall |
| `unbounded-queue` | No limit between voice and speaker | Queue depth, and stale audio after a barge-in |
| `no-cancel` | Barge-in does not cancel the tasks | The agent talks over the caller |
| `echo` | The agent's voice leaks into its own input | It interrupts itself |
| `wrong-price` | The model invents a price | The number check speaks the fixed sentence |
| `empty-stt` | The transcript is empty | The agent asks again, once |

## d. Data and downloads

Everything new goes in `data/p16_models/`. Nothing is committed.

| Item | Size (measured) | Licence |
|---|---|---|
| `Systran/faster-whisper-base.en`, `model.bin` and three small files | 145 MB + 3 MB | MIT |
| `Systran/faster-whisper-tiny.en` | 76 MB + 3 MB (small files are an estimate) | MIT |
| 4 English Kokoro voices at revision `1939ad2a` | 2 MB | Apache-2.0 |
| Kokoro 8-bit, `model_quantized.onnx`. Only if question 1 is a yes | 92 MB | Apache-2.0 |

About 320 MB in total.

**Two corrections to the brief I was given**

- `data/p14_models/whisper` holds `base.en.pt`, an OpenAI checkpoint. faster-whisper can't load that format.
- The Hugging Face cache has a `faster-whisper-base.en` folder, but its `model.bin` is missing.

**Reused, read-only:** `data/kokoro_onnx` (P5) and `data/nightdesk/gguf/prompt-q4.gguf` (P10).

**Written here, committed as text:** 10 dev calls and 20 test calls, with the right slots and the right quote. 16 test calls have a listed price and 4 do not. Prices and callback times are chosen before any test run.

**Caller audio** is made once with Kokoro voices that differ from the agent's, and cached, so it uses no CPU while turns are timed. Demo audio in the deck is synthetic, and `NOTICE.md` will say so.

## e. Packages to install

**None.** Everything needed is installed: faster-whisper 1.2.1, ctranslate2 4.9.4, silero-vad 6.2.3, llama-cpp-python 0.3.38, onnxruntime 1.31.1, sounddevice 0.5.6, soxr 1.1.0, espeakng-loader 0.2.4.

`espeakng-loader` carries the GPL espeak-ng library. It is used as an installed tool to turn text into phonemes. No espeak code is copied into this repo.

## f. Tests

| Acceptance criterion | Test | xfail risk |
|---|---|---|
| [E] p50 at or under 3 s on CPU | `test_voice_to_voice_p50`, saved run | **high**, see section i |
| [E] Agent silent within 300 ms of the caller speaking, 9 of 10 | `test_barge_in_stop`, saved run of 30 trials | medium |
| [V] No event-loop stall over 50 ms | `test_no_stall`, heartbeat in the saved runs | medium on busy cores |
| The heartbeat works | `test_heartbeat_sees_a_blocking_call` | none |
| [V] Clean shutdown | `test_no_orphan_tasks`, after a normal end, a barge-in and an error | none |
| `agent.py` under 600 lines | `test_agent_size` | none |
| Latency log fields | `test_latency_fields`: all 8 names, in order, on one monotonic clock | none |
| The log agrees with the recording | `test_log_matches_stereo`: within 20 ms | low |
| Quotes | `test_quotes_text_only`: 20 of 20 on typed text. The audio result is reported | low |
| No invented price is spoken | `test_wrong_price_is_blocked` | none |
| Backpressure | `test_queue_is_bounded` | none |
| No stale audio after a barge-in | `test_flush_drops_old_turn` | none |
| Child or pet in a car | `test_911_first` | none |
| Interfaces are generic | `test_agent_imports_no_model` | none |
| Microphone is never opened by accident | `test_only_live_opens_a_device` | none |

Pipeline tests use fake stages with set delays, so they run fast and need no model.

## g. The demo

`./vl -m p16_agent demo`. About 2 minutes (estimate), played through aplay.

| Time | What the user sees and hears |
|---|---|
| 0:00 to 0:10 | The line, the models in use, and "simulated caller, invented prices" on screen |
| 0:10 to 1:20 | A car lockout call. The caller interrupts the quote to correct the lock type. The agent stops and quotes again |
| 1:20 to 1:40 | The job ticket: address, lock, quote, callback time |
| 1:40 to 2:00 | The waterfall for each turn, and how fast the agent went quiet |

The call runs live. The stereo WAV is saved beside it.

## h. Deck outline

About 20 slides, built like `p01.html`.

| Slide | Widget | Real numbers |
|---|---|---|
| Title, and the missed call | | |
| Hear the call | stereo player with a moving state label | demo output |
| Where P16 sits | | |
| The event loop | step through tasks | drill output |
| Frames | slider: frame length to samples and bytes | |
| Bounded queues | fill and drain a queue | depth, bounded against unbounded |
| Blocking the loop | | heartbeat stall |
| Ears | stop-time slider | wait against early cut-offs |
| Speech to text | | time and accuracy, tiny against base |
| Words and facts | edit a sentence, see the number check | quote accuracy with interval |
| Voice | trim slider on a waveform | first audio, silence removed |
| In turn or side by side | animated timeline | sequential against streaming |
| **The waterfall** | choose a turn | p50 and p95 with intervals |
| Three biggest wins | | milliseconds gained, and what each cost |
| Barge-in | state machine to click through | stop times over 30 trials |
| Measuring it honestly | | log against recording |
| Break it | | six fault outputs |
| Map, numbers, defend it, quiz, your day | reveal questions, quiz | |

The deck will also say:

- The callers are synthetic voices on a clean line. Real callers are harder.
- The attorney-general cases are about fake-local networks, not about answer speed. This agent does not stop scams.
- The spec's comparison numbers come from blogs and self-reports.

## i. Compute

**Measured on 23 Dec: one thread, with cores 0-7 at 98% busy.** This is close to the worst case.

| Work | Result |
|---|---|
| Kokoro, "Which address are you at?" | 4.7 s for 1.8 s of audio |
| Kokoro, "That comes to eighty five dollars." | 6.9 s for 2.4 s of audio |
| Kokoro, silence before the first sound | 314 to 380 ms in every clip |
| Kokoro, stopped in the middle of a run | stops within 10 ms |
| OpenAI Whisper `base.en` in torch | 4.9 to 6.3 s a clip, all 4 transcripts right |

**Measured in P10:** the Q4 model gives a first token in 48 ms with a warm prompt cache, and 22.7 tokens/s, at 4 threads.

**The budget for one turn.** Only the model line rests on a measurement.

| Stage | Estimate |
|---|---|
| Waiting to be sure the caller has finished | 500 ms (a setting) |
| Speech to text, partly hidden by starting early | 200 to 600 ms |
| Model, first clause of about 8 to 12 tokens | 400 to 700 ms |
| Kokoro, first clause at 4 threads | 600 to 1,500 ms |
| **Total** | **1.7 to 3.3 s** |

So 3 s is possible and not certain. What can bring it down, in the order I would try it:

1. Trim the silence at the start of each clip. About 300 ms, at no cost.
2. Start speech to text at the first pause, before the turn is confirmed.
3. Speak the first clause and not the whole first sentence.
4. Ask the model for short replies.
5. `tiny.en`, if quotes stay right on dev.
6. The 8-bit Kokoro, if it is approved. I keep it only if it proves faster and its speech is still transcribed correctly.

P3 warns about the first line. On its read sentences, a 500 ms wait cut off 35% of turns early, and 900 ms cut off 5%. Callers give short answers here, so I will choose the wait on dev calls and always report early cut-offs beside it.

**How the headline is measured**

- Start: the last audible sample of the caller's clip, known exactly.
- End: the first audible sample of the agent's reply. Silence does not count.
- The virtual speaker runs in real time. A real sound card adds its own delay, so that is a separate line and is not measured in the build.
- 50 turns from the test calls. Intervals come from a bootstrap over calls, because turns in one call are related. With 50 turns, p95 rests on about 3 turns, and the deck will say so.
- Every turn counts, also the ones with a wrong transcript or an early cut-off.
- All replies are synthesized live. A cached clip never counts in the headline.

**Windows needed: 4, plus 1 spare.** One turn takes about 10 s of real time (estimate), so 50 turns take about 9 minutes.

| Window | Work | Length |
|---|---|---|
| 1 | Each stage alone, by thread count. Go or no-go for Kokoro | 15 min |
| 2 | 50 turns, sequential baseline. 50 turns, streaming | 25 min |
| 3 | The optimization steps on dev, one at a time | 25 min |
| 4 | Final 50 test turns, 20 quotes from the same calls, 30 barge-in trials | 25 min |

Long runs are split into parts under 3 minutes that can resume.

## j. Risks and open questions

**Risks**

1. *Kokoro is too slow.* If window 1 shows the first clause takes over 1.5 s, I stop and report before building around it.
2. *The stages compete.* The model and the voice overlap on 8 shared cores. Thread counts are chosen by measurement, and more is not always faster: P10 fell from 22.7 to 4.4 tokens/s when it went from 4 threads to 8.
3. *Simulated callers flatter the result.* The voices are clean, and Kokoro speaks on both sides.
4. *Addresses.* A transcript can get a street wrong. The agent reads the address back, and address accuracy is reported apart from quote accuracy.
5. *False barge-ins.* A cough or "mhm" could stop the agent. 10 trials measure that.
6. *Heartbeat stalls* can come from other programs on the same cores. Machine load is saved with each run.
7. *Imports from open branches.* P3 and P10 are not merged. Both must stay on their build branches.
8. *Memory.* 8 GB was free on 23 Dec. Models are loaded once, in one process.

**Questions for the orchestrator**

1. May I download the 8-bit Kokoro (92 MB)? I recommend yes: it is the cheapest second try if the full model is too slow.
2. If neither Kokoro reaches 3 s, I recommend keeping Kokoro, marking the test xfail and showing where the time goes. The other choice is Piper, which needs a new package. Do you agree?
3. A small set of fixed sentences could be made in advance and played at once. I would report that as a separate line and never in the headline. Is it worth having?

## k. Build order

1. **M0 Drills:** queue, cancel, unbounded, blocking.
2. **M1 Go or no-go:** fetch the models, `probe`, window 1. Message the orchestrator with the result.
3. **M2 Ears and simulated line:** real-time frames, both detectors, exact end of speech.
4. **M3 Locksmith logic:** slots, prices, number check, calls, and the typed-text quote test.
5. **M4 Sequential agent:** all stages in turn. This is the baseline.
6. **M5 Streaming agent:** bounded queues and tasks. Window 2.
7. **M6 Barge-in:** states, cancellation, flush, how much was heard.
8. **M7 Measuring:** log, heartbeat, stereo check, waterfall.
9. **M8 Optimization:** windows 3 and 4. Settings are chosen on dev only. Test runs once.
10. **M9 Faults, demo, deck, README, PR.**
