"""Where the time goes: the median turn of each saved run, stage by stage."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from p16_agent import OUTPUT_DIR, SHARED_CORES
from p16_agent.console import STAGES, spans
from p16_agent.measure import paths, summary
from p16_agent.trace import load_turns

COLOURS = ("#9aa5b1", "#1f4e9e", "#4f86d9", "#c2573a", "#e3a08c")
TARGET_MS = 3000


def middle_spans(name: str) -> list[tuple[str, float, float]]:
    """Median start and end of every stage. Medians do not add up exactly, so the total is printed beside them."""
    rows = [spans(t) for t in load_turns(paths(name)[0]) if t["answer_ms"] and t["t_tts_first_audio"]]
    return [(rows[0][i][0], float(np.median([r[i][1] for r in rows])), float(np.median([r[i][2] for r in rows]))) for i in range(len(STAGES))]


def plot(names: list[str]) -> str:
    fig, axes = plt.subplots(len(names), 1, figsize=(9, 2.1 * len(names) + 0.6), sharex=True, squeeze=False)
    for ax, name in zip(axes[:, 0], names):
        for row, ((stage, begin, end), colour) in enumerate(zip(middle_spans(name), COLOURS)):
            ax.barh(row, end - begin, left=begin, color=colour, height=0.7)
            ax.text(end + 40, row, f"{end - begin:.0f} ms", va="center", fontsize=8)
        ax.set_yticks(range(len(STAGES)), [s[0] for s in STAGES], fontsize=8)
        ax.invert_yaxis()
        ax.axvline(summary(name)["p50"], color="black", lw=1)
        ax.axvline(TARGET_MS, color="#999999", lw=1, ls=":")
        ax.set_title(f"{name}: first sound at p50 {summary(name)['p50']:.0f} ms", fontsize=10, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1, 0].set_xlabel(f"ms after the caller's last word (medians, {SHARED_CORES})", fontsize=8)
    fig.tight_layout()
    path = OUTPUT_DIR / "waterfall.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


def run(names: list[str]) -> None:
    for name in names:
        s = summary(name)
        print(f"\n{name}: p50 {s['p50']:.0f} ms, p95 {s['p95']:.0f} ms, {s['turns']} turns")
        for stage, begin, end in middle_spans(name):
            print(f"  {stage:<32} from {begin:6.0f} to {end:6.0f} ms   {end - begin:6.0f} ms")
    print("\nsaved", plot(names))
