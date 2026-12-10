"""Block diagram and flowchart for the report (Methodology section).

    python -m docs.report.diagrams      (or run as a script)

Saves results/figures/method_block_diagram.png and method_block_flowchart.png.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from analysis.plot_style import COLORS, INK, INK_SECONDARY, apply_style, save_figure

FILL_DSP = "#dbe8f8"
FILL_IO = "#eeede8"
FILL_THREAD = "#e3f4ec"


def box(ax, x, y, w, h, text, fill, size=8.5, weight="normal"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                linewidth=0.9, edgecolor=INK_SECONDARY, facecolor=fill))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=INK, weight=weight, wrap=True)


def arrow(ax, x0, y0, x1, y1, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=10,
                                 linewidth=1.0, color=INK_SECONDARY, linestyle=ls))


def block_diagram() -> Path:
    """Processing chain (top) and the two threads that use it (bottom)."""
    fig, ax = plt.subplots(figsize=(10.0, 4.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    ax.grid(False)

    # --- processing chain
    stages = [("File /\nmicrophone", FILL_IO), ("Graphic\nEQ", FILL_DSP), ("Distortion", FILL_DSP),
              ("Chorus", FILL_DSP), ("Flanger", FILL_DSP), ("Echo", FILL_DSP), ("Reverb", FILL_DSP),
              ("Output\ngain + limiter", FILL_DSP), ("Sound card /\nfile", FILL_IO)]
    xs = [0.55 + i * 1.11 for i in range(len(stages))]
    for x, (label, fill) in zip(xs, stages):
        box(ax, x, 3.85, 0.98, 0.62, label, fill)
    for x0, x1 in zip(xs[:-1], xs[1:]):
        arrow(ax, x0 + 0.49, 3.85, x1 - 0.49, 3.85)
    ax.text(5.0, 4.42, "ProcessingChain: one block of N samples x 2 channels (float32) passes every module in order",
            ha="center", fontsize=8.5, color=INK_SECONDARY)

    # --- audio thread
    box(ax, 2.55, 2.35, 4.7, 0.5, "Audio thread (PortAudio callback, every N / fs seconds)", FILL_THREAD,
        weight="bold")
    steps = ["cut next block\n(file in memory)", "chain.process\n(block)", "time it, count\nunderruns",
             "last_output_block\n(for the GUI)"]
    for i, s in enumerate(steps):
        box(ax, 0.75 + i * 1.2, 1.55, 1.05, 0.62, s, "white", size=7.8)
        if i:
            arrow(ax, 0.75 + (i - 1) * 1.2 + 0.53, 1.55, 0.75 + i * 1.2 - 0.53, 1.55)
    arrow(ax, 2.55, 2.6, 2.55, 3.52, ls="--")

    # --- GUI thread
    box(ax, 7.45, 2.35, 4.7, 0.5, "GUI thread (tkinter main loop)", FILL_THREAD, weight="bold")
    gui = ["slider moved", "chain.set_param\n(\"echo.mix\", 0.4)", "only targets /\ndirty flags change",
           "timers: spectrum\n20 fps, status 2 Hz"]
    for i, s in enumerate(gui):
        box(ax, 5.65 + i * 1.2, 1.55, 1.05, 0.62, s, "white", size=7.8)
        if 0 < i < 3:
            arrow(ax, 5.65 + (i - 1) * 1.2 + 0.53, 1.55, 5.65 + i * 1.2 - 0.53, 1.55)
    arrow(ax, 7.45, 2.6, 7.45, 3.52, ls="--")
    arrow(ax, 4.35, 1.0, 9.25, 1.0, style="<|-", ls=":")
    arrow(ax, 9.25, 1.14, 9.25, 1.0, style="-", ls=":")
    arrow(ax, 4.35, 1.14, 4.35, 1.0, style="-", ls=":")
    ax.text(6.8, 0.78, "the GUI reads last_output_block and stats() (no locks)", ha="center", fontsize=7.5, color=INK_SECONDARY)
    ax.text(5.0, 0.35, "Heavy work (coefficients, correction) is done by the audio thread at the start of the next "
            "block, only after a change.", ha="center", fontsize=8, color=INK_SECONDARY, style="italic")
    return save_figure(fig, "method_block_diagram")


def flowchart() -> Path:
    """What every Processor does with one block (here: the graphic EQ)."""
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    ax.set_xlim(0, 6.2)
    ax.set_ylim(0, 5.6)
    ax.axis("off")
    ax.grid(False)
    cx = 2.4
    nodes = [
        (5.15, "Input block x  (N x C, float32)", FILL_IO),
        (4.35, "Bypass on?", "white"),
        (3.55, "Slider changed (dirty flag)?\nyes: compute corrected gains once", FILL_THREAD),
        (2.75, "Smoothers settled?\nno: advance them N samples, redesign biquads", FILL_THREAD),
        (1.95, "sosfilt(sos, x, zi)  ->  y, new zi\n(state kept for the next block)", FILL_DSP),
        (1.15, "Output block y  (float32)", FILL_IO),
    ]
    for y, text, fill in nodes:
        box(ax, cx, y, 4.0, 0.56, text, fill, size=8.2)
    for (y0, _, _), (y1, _, _) in zip(nodes[:-1], nodes[1:]):
        arrow(ax, cx, y0 - 0.28, cx, y1 + 0.28)
    # bypass shortcut
    arrow(ax, cx + 2.0, 4.35, 5.6, 4.35, style="-")
    arrow(ax, 5.6, 4.35, 5.6, 1.15, style="-")
    arrow(ax, 5.6, 1.15, cx + 2.0, 1.15)
    ax.text(5.68, 2.8, "yes: y = x", rotation=90, va="center", fontsize=8, color=INK_SECONDARY)
    ax.text(cx, 0.45, "Block equivalence: processing in one piece or in blocks of any size\n"
            "gives the same output (difference < 1e-5), tested for every module.",
            ha="center", fontsize=8, color=INK_SECONDARY, style="italic")
    return save_figure(fig, "method_block_flowchart")


if __name__ == "__main__":
    apply_style()
    print("saved", block_diagram())
    print("saved", flowchart())
