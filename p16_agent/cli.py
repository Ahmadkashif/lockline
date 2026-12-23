"""Every command and every knob."""
from __future__ import annotations

import argparse
from dataclasses import fields, replace


def add_knobs(p: argparse.ArgumentParser, config: str = "tuned") -> None:
    p.add_argument("--config", choices=("baseline", "streaming", "tuned"), default=config, help="the starting point; the knobs below change it")
    p.add_argument("--vad", choices=("ours", "silero"), help="ours is P3's detector")
    p.add_argument("--stop-ms", type=int, help="silence that ends a turn")
    p.add_argument("--pause-ms", type=int, help="silence that starts early work")
    p.add_argument("--stt", choices=("base.en", "tiny.en"))
    p.add_argument("--stt-window-s", type=int, help="seconds of audio Whisper reads: 30 is its normal, 10 is faster")
    p.add_argument("--early", choices=("none", "stt", "all"), help="what starts at the first pause")
    p.add_argument("--streaming", choices=("on", "off"))
    p.add_argument("--first-piece", choices=("sentence", "clause"))
    p.add_argument("--trim", choices=("on", "off"), help="cut the silence before the voice")
    p.add_argument("--voice-model", choices=("full", "8bit"))
    p.add_argument("--queue-size", type=int)
    p.add_argument("--filler", choices=("on", "off"), help="play a ready-made sentence while the answer is made")
    for stage in ("stt", "llm", "tts"):
        p.add_argument(f"--threads-{stage}", type=int)


def config_from(args):
    from p16_agent.session import CONFIGS, Config

    given = {f.name: getattr(args, f.name, None) for f in fields(Config)}
    given = {k: {"on": True, "off": False}.get(v, v) if isinstance(v, str) else v for k, v in given.items() if v is not None}
    return replace(CONFIGS[args.config], **given)


def build_parser() -> argparse.ArgumentParser:
    from p16_agent.session import INJECTIONS

    parser = argparse.ArgumentParser(prog="p16_agent", description="Lockline: a locksmith's phone line in raw asyncio.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("fetch", help="download the models and record their hashes")
    p = sub.add_parser("demo", help="one call with an interruption, then where the time went")
    p.add_argument("--no-audio", action="store_true")
    p.add_argument("--save", default="p16_agent/outputs/demo_call.wav", metavar="WAV")
    p.add_argument("--interrupt-after", type=float, default=1.6, metavar="S", help="seconds into the quote")
    p.add_argument("--inject", choices=INJECTIONS, default="")
    add_knobs(p)
    p = sub.add_parser("live", help="your own microphone. Wear headphones")
    p.add_argument("--headphones", action="store_true", help="say that you wear them: turns interrupting on")
    p.add_argument("--input", help="sound device for the microphone")
    p.add_argument("--output", help="sound device for the speaker")
    p.add_argument("--hour", type=int, default=14, help="hour of the day, for the night fee")
    add_knobs(p)
    p = sub.add_parser("probe", help="time each model stage alone")
    p.add_argument("--stage", choices=("tts", "stt", "llm", "voices", "windows"), required=True)
    p.add_argument("--threads", type=int, nargs="+", default=[4])
    p.add_argument("--repeats", type=int, default=5)
    p = sub.add_parser("drills", help="four asyncio exercises")
    p.add_argument("--which", nargs="*", choices=("queue", "unbounded", "cancel", "blocking"), default=[])
    p = sub.add_parser("waterfall", help="where the time goes, from saved runs")
    p.add_argument("--names", nargs="+", required=True)
    p = sub.add_parser("steps", help="saved runs side by side, each against the one before")
    p.add_argument("--names", nargs="+", required=True)
    p = sub.add_parser("call", help="one scripted call, live")
    p.add_argument("--id", default="d01")
    p.add_argument("--interrupt-after", type=float, metavar="S", help="talk over the quote after this many seconds")
    p.add_argument("--save", metavar="WAV", help="write the call in stereo")
    p.add_argument("--inject", choices=INJECTIONS, default="")
    add_knobs(p)
    p = sub.add_parser("latency", help="answer time over many calls; repeat the command to go on")
    p.add_argument("--name", required=True)
    p.add_argument("--split", choices=("dev", "test"), default="dev")
    p.add_argument("--limit", type=int, help="only the first N calls")
    p.add_argument("--minutes", type=float, default=2.4)
    add_knobs(p)
    p = sub.add_parser("quotes", help="typed calls: right price, right time?")
    p.add_argument("--split", choices=("dev", "test"), default="dev")
    p = sub.add_parser("barge", help="how fast the agent goes quiet")
    p.add_argument("--trials", type=int, default=30)
    p.add_argument("--name", default="barge")
    p.add_argument("--quiet-trials", type=int, default=12)
    p.add_argument("--split", choices=("dev", "test"), default="test")
    p.add_argument("--minutes", type=float, default=2.4)
    add_knobs(p)
    return parser


def quotes(args) -> None:
    from p16_agent.measure import quotes_typed, wilson

    rows = quotes_typed(args.split)
    for row in rows:
        if not (row["quote"] and row["address"]):
            print(row)
    right = sum(r["quote"] for r in rows)
    low, high = wilson(right, len(rows))
    print(f"typed calls, {args.split}: quotes right {right} of {len(rows)} (95% interval {low:.0%} to {high:.0%}), "
          f"addresses right {sum(r['address'] for r in rows)}, 911 said first in {sum(r['warned'] for r in rows)}")


def one_call(args) -> None:
    from p16_agent.console import play_call
    play_call(args.id, config_from(args), args.interrupt_after, args.save)


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "fetch":
        from p16_agent.fetch import fetch
        fetch()
    elif args.command == "demo":
        from p16_agent.demo import run
        run(config_from(args), args.save, not args.no_audio, args.interrupt_after)
    elif args.command == "live":
        from p16_agent.console import live
        live(config_from(args), args.hour, args.input, args.output, args.headphones)
    elif args.command == "probe":
        from p16_agent.probe import run
        run(args.stage, args.threads, args.repeats)
    elif args.command == "drills":
        from p16_agent.drills import run
        run(args.which)
    elif args.command == "steps":
        from p16_agent.measure import print_steps
        print_steps(args.names)
    elif args.command == "waterfall":
        from p16_agent.waterfall import run
        run(args.names)
    elif args.command == "call":
        one_call(args)
    elif args.command == "latency":
        from p16_agent.measure import print_summary, run_latency
        done = run_latency(args.name, args.split, config_from(args), args.minutes, args.limit)
        print_summary(args.name)
        print("all calls done" if done else "not finished: run the same command again")
    elif args.command == "quotes":
        quotes(args)
    elif args.command == "barge":
        from p16_agent.measure import print_barge, run_barge
        print_barge(run_barge(args.trials, args.quiet_trials, config_from(args), args.split, args.minutes, args.name))
