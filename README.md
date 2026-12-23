# Lockline

Answers a solo locksmith's line fast, so a locked-out caller doesn't dial the next listing.

P16 of a 20-build voice AI portfolio: **Bare-metal Voice Agent**. Written with Claude Code; `CLAUDE.md` holds the rules the agent follows.

**Customer:** Solo mobile locksmiths.

**The problem, in their words** (paraphrased from research notes): "Every call I miss with my hands in a door goes to a fake-local call-centre network."

**Status:** Built and tested on simulated calls. Not ready for a real line.

**The number:** from the caller's last word to the first audible answer, p50 over the 20 test calls:

- **4.2 s** in the official run, on busy cores. The target is 3 s, so it is **missed**.
- **2.0 s** in a repeat with the same frozen settings and the other builds paused.

**The flaw to know about:** "mm-hmm" and "okay" mean "go on", but they stop the agent every time (8 of 8).

## What it does

A caller speaks. The agent asks for the address, what is locked and the lock type. It gives a price from a table and says when the locksmith will call back. The caller can talk over it at any time.

It is one Python process with raw asyncio and no agent framework: Whisper base.en hears, Qwen2.5-0.5B words the sentence, Kokoro-82M speaks. Everything runs on the CPU, with no network. `agent.py` is under 300 lines and knows nothing about locks or models.

Code picks the price and the next step. The model only words the sentence. Every number it writes is checked before it is spoken. If a child or pet is locked in a car, the agent first says to call 911.

All names, streets and prices are invented. The attorney-general cases about locksmiths are about fake-local networks, not answer speed. This agent does not stop those scams.

## Results on the 20 test calls

The settings were chosen on other calls and then frozen. Callers are clean synthetic voices. Ranges are 95% intervals. **Every speed was measured on 8 logical CPUs that share physical cores with other work.**

| Measure | Official run | Repeat, same frozen settings, other builds paused | Target |
|---|---|---|---|
| First audible answer, p50 | **4.2 s** (3.6 to 4.9) | 2.0 s (1.9 to 2.1) | 3 s |
| The same, p95 | **7.2 s** (6.2 to 8.0) | 3.2 s (2.9 to 3.5) | none |
| Turns | 81 | 80 | 50 |
| Right price and callback time | 20 of 20 (84% to 100%) | 20 of 20 | none |
| Addresses exactly right | 17 of 20 (64% to 95%) | 18 of 20 | none |
| Worst event-loop delay | 115 ms, 19 over the limit | 31 ms, none over | 50 ms |
| Tasks left running after a call | 0 | 0 | 0 |

The official run: load 6.9 to 15.6. One of the 20 calls (t20) overlapped extra processes from another build. It stays the official result, and the two runs are never mixed.

**What the repeat shows: shared CPUs can double a voice agent's response time.** Nothing changed but the neighbours. On the 77 turns that match one to one, the median turn came 2.1 s sooner, and 76 of the 77 were faster. All three model stages got faster together. The machine's state during the repeat is in `p16_agent/outputs/run_repeat_machine.txt`. It is one repeat, run in two sittings (18 calls, then 2).

- **Where the time goes** in a middle turn, official then repeat: speech to text 560 and 242 ms, the model's first clause 1186 and 452 ms, the voice's first clause 2082 and 940 ms. The 865 ms wait for the end of the turn runs at the same time as that work.
- **Two official calls ended with no address saved.** Whisper wrote "515, Saffron Boulevard" and "4,310 anchorway", and the address rule matched neither. The rule stays as it is, because changing it for these two would be tuning on the test calls. The third address had one wrong word. What the agent said to those two callers was false, and that is fixed: see [Changed after the test run](#changed-after-the-test-run).

**Interruptions**

| | First run | Repeat, with the trial fixed |
|---|---|---|
| Quiet within 300 ms (target 9 of 10) | 21 of 21 valid trials | **30 of 30** (89% to 100%), median 101 ms, worst 141 ms |
| Trials left out | 9 of 30 | 0 |
| Stopped by "mm-hmm" or "okay" (it should not) | 8 of 8 | **8 of 8** |
| Stopped by a cough (it should not) | 0 of 4 | 0 of 4 |

In 9 trials of the first run the agent was already silent when the caller began, so there was nothing to stop. My first count called those wins. Now each trial waits until the agent is audible.

![Waterfall](p16_agent/outputs/waterfall.png)

## Changed after the test run

**One sentence.** When no address was saved, the agent still told the caller "we have you at the address you gave". Now it says: "I don't have your address yet. The locksmith will confirm it when they call you back." The model may not reword it. The job ticket says ADDRESS MISSING. A test covers this.

**No timing or quote number on this page depends on it.** All of them come from the saved runs, made before the change, and I did not run the calls again. The change affects only the goodbye in calls with no saved address. Those were 2 of the 81 official turns and 1 of the 80 repeat turns. Quote accuracy looks only at the price step. The address counts don't change, because the rule that finds an address did not change.

## What made it faster

Six dev calls, one change at a time, compared on the same turns. The p50 went from 5.5 s to 2.4 s.

| Change | Median change on the same turns | What it cost |
|---|---|---|
| Speak the first clause, not the whole sentence | **−1030 ms** (−1380 to −200) | The start of a sentence is heard before its end is written |
| Whisper reads a 10 s window, not 30 s | **−700 ms** (−1020 to −580) | It sometimes loops ("It it it"), so a check and a second read are needed |
| Start work at the first 200 ms pause | **−670 ms** (−821 to −620) | Wasted work when the caller was only pausing (3 times on test) |
| Cut the silence at the start of each voice clip | −333 ms (−529 to −157) | None found |
| Stream every stage | −89 ms (−379 to +21) | Almost no gain alone: an answer is one sentence |

**Tried and not kept**

| Tried | Result |
|---|---|
| 8-bit Kokoro, a third of the size | Slower: 1788 ms against 1218 ms for "That will be 85 dollars," at 4 threads |
| End the turn after 500 ms of silence, not 800 | +370 ms. A shorter wait can't cause that, so it shows how much the machine's load moves these numbers |
| Voice on 8 threads, not 4 | +30 ms, no clear change (16 turns) |

**The loop check.** On 50 dev lines the 10 s window looped on 3, and each was read again with the full 30 s. The slowest took 3.8 s in the saved run, and 1.6 s in an earlier run whose output I did not keep. Those turns count in every number above.

**A ready-made sentence, reported apart.** With `--filler on` the agent says "Okay, one moment." first. It starts at a p50 of 0.9 s. The first real answer then came at a p50 of 4.5 s (24 dev turns). That run had about twice the load of the 2.4 s run, so the two don't show what the sentence costs. The headline never counts it.

## A mistake worth knowing

The first timing run logged a 433 ms wait for a timer set to 800 ms. Frames that arrived during the greeting were dropped, so the clock that counts frames ran behind. I fixed it, added two tests and ran everything again. The wrong table is kept in `p16_agent/outputs/run_clock_bug.txt`.

## Run it

From this folder:

```
./vl -m p16_agent fetch                              # models, 320 MB, once
./vl -m p16_agent demo                               # one call with an interruption, then its waterfall
./vl -m p16_agent call --id d06 --inject echo        # break it on purpose
./vl -m p16_agent drills                             # four asyncio exercises
./vl -m p16_agent waterfall --names test_final       # the bars, from saved runs
./vl -m p16_agent live --headphones                  # your own voice and microphone
./vl -m pytest p16_agent -q
```

Every setting is a flag. `./vl` runs the shared environment of the study-track workspace on 8 of the 16 cores at low priority. Outside that workspace, use any Python 3.12 environment with numpy, scipy, matplotlib, torch (CPU), faster-whisper, llama-cpp-python, onnxruntime, soundfile, sounddevice, soxr, silero-vad and espeakng-loader. It also imports code from two earlier builds in the workspace: P3 (`--vad ours`) and P10.

The build never opened a microphone. `live` is untested on a real one. `docs/RECORDING.md` has the script for the owner.

**Not built here:** speech to text from scratch is P12 and the voice from scratch is P15. This build uses the libraries. There is no echo cancellation, so use headphones.

## Read more

- `docs/BRIEF.md`: the customer brief: what changes, the demo, the number, what not to claim.
- `docs/SPEC.md`: the full project spec from the roadmap.
- `PLAN.md`: the build plan, written before the code.
- `p16_agent/outputs/`: the saved output of every run on this page.
- Deck: `../../study-track/tours/p16.html`
- `CLAUDE.md`: the rules the building agent follows.

## Licence

Code and docs: MIT (see `LICENSE`). Third-party data and anything derived from it keep their own licences, listed in `NOTICE.md`.

## Contributing

Commits and pull requests follow `~/Desktop/code/GITHUB-WORKFLOW.md`. Read it before any git or GitHub command.
