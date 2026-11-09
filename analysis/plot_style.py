"""Shared plot style for every report figure (README section 13).

Usage::

    from analysis.plot_style import apply_style, freq_axis, save_figure

    apply_style()
    fig, ax = plt.subplots()
    ax.semilogx(f, mag_db, label="Measured")
    freq_axis(ax)
    save_figure(fig, "eq_response_rock")   # -> results/figures/eq_response_rock.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator

FIGURE_DIR = Path(__file__).resolve().parent.parent / "results" / "figures"
DPI = 300

# Categorical colours in a fixed order (colour-blind safe for neighbouring
# series). Series 1 always gets COLORS[0], series 2 COLORS[1], ...
COLORS = [
    "#2a78d6",  # blue
    "#eb6834",  # orange
    "#1baf7a",  # aqua
    "#eda100",  # yellow
    "#e87ba4",  # magenta
    "#008300",  # green
    "#6250d6",  # violet
    "#e34948",  # red
]
INK = "#0b0b0b"         # titles, values
INK_SECONDARY = "#52514e"  # axis labels, tick labels
GRID = "#e1e0d9"        # hairline grid
AXIS = "#c3c2b7"        # axis spines

# Octave tick marks used on every frequency axis (the EQ band centres).
FREQ_TICKS = [31.25, 62.5, 125, 250, 500, 1000, 2000, 4000, 8000, 16000]
FREQ_TICK_LABELS = ["31", "63", "125", "250", "500", "1k", "2k", "4k", "8k", "16k"]


def apply_style() -> None:
    """Set the common matplotlib style. Call once before creating figures."""
    mpl.rcParams.update({
        "figure.figsize": (7.0, 4.0),
        "figure.dpi": 100,
        "figure.facecolor": "white",
        "figure.constrained_layout.use": True,
        "savefig.dpi": DPI,
        "savefig.facecolor": "white",
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.labelcolor": INK_SECONDARY,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.titlecolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.prop_cycle": mpl.cycler(color=COLORS),
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "lines.linewidth": 1.5,
        "lines.markersize": 5,
        "legend.fontsize": 9,
        "legend.frameon": False,
    })


def freq_axis(ax, ylabel: str | None = "Magnitude (dB)",
              fmin: float = 20.0, fmax: float = 20000.0) -> None:
    """Log frequency axis from 20 Hz to 20 kHz with octave ticks.

    ``ylabel`` defaults to the README magnitude label; pass another text
    (e.g. "Group delay (ms)") or ``None`` to leave the y label unchanged.
    """
    ax.set_xscale("log")
    ax.set_xlim(fmin, fmax)
    ax.xaxis.set_major_locator(FixedLocator(FREQ_TICKS))
    ax.set_xticklabels(FREQ_TICK_LABELS)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Frequency (Hz)")
    if ylabel is not None:
        ax.set_ylabel(ylabel)


def save_figure(fig, name: str) -> Path:
    """Save ``fig`` as results/figures/<name>.png at 300 dpi and return the path."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / f"{name}.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path
