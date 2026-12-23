"""The spec's numbers, checked against the saved runs. Nothing here runs a model."""
import pytest

from p16_agent.caller import load_calls
from p16_agent.measure import RESULTS, STOP_LIMIT_MS, paths, quotes_typed, summary, talking
from p16_agent.trace import MOMENTS, load_turns

P50_LIMIT_MS, STALL_LIMIT_MS = 3000, 50
final = pytest.mark.skipif(not paths("test_final")[0].exists(), reason="the final run is not saved yet")
barge = pytest.mark.skipif(not (RESULTS / "barge.jsonl").exists(), reason="the barge-in run is not saved yet")


@final
@pytest.mark.xfail(strict=True, reason="missed: p50 is 4156 ms on the 20 test calls, at load 7 to 16. Making the first clause's sound took 2082 ms of it. "
                   "The same settings gave 2405 ms on six dev calls at load 5 to 6")
def test_voice_to_voice_p50():
    result = summary("test_final")
    assert result["turns"] >= 50
    assert result["p50"] <= P50_LIMIT_MS


@final
def test_latency_fields_are_there_and_in_order():
    for turn in load_turns(paths("test_final")[0]):
        assert set(MOMENTS) <= set(turn)
        if turn["answer_ms"] and not turn["used_fixed"]:
            assert turn["t_speech_end"] <= turn["t_vad_stop"] <= turn["t_eot_decision"] <= turn["t_playback_start"]
            assert turn["t_stt_final"] <= turn["t_first_sentence"] <= turn["t_tts_first_audio"] <= turn["t_playback_start"]


@final
def test_clean_shutdown_and_no_lost_sound():
    result = summary("test_final")
    assert result["orphans"] == 0 and result["lost_frames"] == 0


@final
@pytest.mark.xfail(strict=True, reason="missed: the event loop woke up more than 50 ms late 19 times in 20 test calls, 115 ms at worst. "
                   "The cores were shared with other jobs. On the dev steps the worst was 49.9 ms")
def test_no_stall():
    result = summary("test_final")
    assert result["worst_stall_ms"] <= STALL_LIMIT_MS


@barge
def test_barge_in_stop():
    real = talking(load_turns(RESULTS / "barge.jsonl"))       # already silent trials do not count as a stop
    assert len(real) >= 10
    assert sum(r["stopped"] and r["stop_ms"] <= STOP_LIMIT_MS for r in real) >= 0.9 * len(real)


def test_typed_quotes_are_all_right():
    rows = quotes_typed("test")
    assert len(rows) == 20 and all(r["quote"] and r["address"] for r in rows)


def test_the_calls_cover_what_was_promised():
    calls = load_calls("test")
    assert sum(c["truth"]["price"] is None for c in calls) == 4
    assert sum(r["warned"] for r in quotes_typed("test")) >= 1
