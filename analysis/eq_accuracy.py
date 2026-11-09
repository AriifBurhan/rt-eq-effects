"""EQ accuracy: target (slider values) vs actual magnitude response of GraphicEQ.

Run from the project root:

    python -m analysis.eq_accuracy

Saves results/figures/eq_response_<setting>.png and prints the error at the
band centres for every test setting.
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):  # also allow "python analysis/eq_accuracy.py"
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")  # only save files, never open a window
import matplotlib.pyplot as plt
import numpy as np

from analysis.plot_style import COLORS, INK, apply_style, freq_axis, save_figure
from dsp.chain import load_presets
from dsp.eq import BAND_FREQS, BAND_LABELS, N_BANDS, GraphicEQ, peaking_sos, section_responses_db

FREQS = np.geomspace(20.0, 20000.0, 2000)
BAND_LINE = "#b9b8b1"  # recessive grey for the individual band curves


# ------------------------------------------------------------ test settings

def preset_gains(preset: dict[str, float]) -> np.ndarray:
    """Slider values of a preset as an array of 10 band gains (dB)."""
    gains = np.zeros(N_BANDS)
    for i in range(N_BANDS):
        gains[i] = preset.get(f"eq.band_{i}_gain_db", 0.0)
    return gains


def test_settings() -> dict[str, tuple[str, np.ndarray]]:
    """{file suffix: (plot title, 10 slider values in dB)}."""
    single = np.zeros(N_BANDS)
    single[5] = 12.0
    alternating = np.where(np.arange(N_BANDS) % 2 == 0, 12.0, -12.0)
    return {
        "single_band": ("Single band +12 dB (1 kHz)", single),
        "alternating": ("Alternating ±12 dB", alternating),
        "rock": ("Preset “Rock”", preset_gains(load_presets()["Rock"])),
    }


def make_eq(gains_db: np.ndarray, correction: int = 1) -> GraphicEQ:
    eq = GraphicEQ()
    for i, g in enumerate(gains_db):
        eq.set_param(f"band_{i}_gain_db", g)
    eq.set_param("correction", correction)
    eq.reset()
    return eq


# ------------------------------------------------------------------ metrics

def band_centre_error(eq: GraphicEQ) -> tuple[float, float]:
    """(max, mean) absolute error in dB between response and sliders at the band centres."""
    err = np.abs(eq.frequency_response(BAND_FREQS) - eq.user_gains_db())
    return float(np.max(err)), float(np.mean(err))


# ------------------------------------------------------------------- figures

def plot_response(suffix: str, title: str, gains_db: np.ndarray) -> Path:
    """Target vs actual response, with each band's own bell in the background."""
    eq = make_eq(gains_db)
    actual = eq.frequency_response(FREQS)
    bands = section_responses_db(
        peaking_sos(BAND_FREQS, eq.filter_gains_db(), eq.get_param("q"), eq.fs), FREQS)
    max_err, _ = band_centre_error(eq)

    fig, ax = plt.subplots()
    for i, band in enumerate(bands):
        ax.plot(FREQS, band, color=BAND_LINE, linewidth=0.8,
                label="Individual bands" if i == 0 else None)
    ax.plot(FREQS, actual, color=COLORS[0], linewidth=1.8, label="Actual response")
    ax.plot(BAND_FREQS, gains_db, linestyle="--", linewidth=1.0, color=INK,
            marker="o", markersize=5, label="Target (slider values)")

    lim = max(6.0, 3.0 * np.ceil((np.max(np.abs([actual, *bands])) + 1.0) / 3.0))
    ax.set_ylim(-lim, lim)
    ax.set_title(f"{title}: max error at band centres {max_err:.1f} dB")
    freq_axis(ax)
    fig.legend(loc="outside lower center", ncols=3)  # below the plot, never on a curve
    return save_figure(fig, f"eq_response_{suffix}")


def print_errors() -> None:
    print(f"{'setting':<14}{'max err (dB)':>14}{'mean err (dB)':>15}")
    for suffix, (_, gains) in test_settings().items():
        max_err, mean_err = band_centre_error(make_eq(gains))
        print(f"{suffix:<14}{max_err:>14.2f}{mean_err:>15.2f}")


def main() -> None:
    apply_style()
    for suffix, (title, gains) in test_settings().items():
        print("saved", plot_response(suffix, title, gains))
    print_errors()


if __name__ == "__main__":
    main()
