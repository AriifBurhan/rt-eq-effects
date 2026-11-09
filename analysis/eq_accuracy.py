"""EQ accuracy analysis (material for the report section "Graphic Equalizer").

Run from the project root:

    python -m analysis.eq_accuracy

Produces:
  results/eq_correction.csv                   error with / without band interaction correction
  results/eq_comparison.csv                   IIR vs linear-phase FIR (error, delay, order, time)
  results/figures/eq_response_<setting>.png   target vs IIR with / without correction
  results/figures/eq_correction_errors.png    max error per setting, with / without correction
  results/figures/eq_iir_vs_fir_<setting>.png target vs IIR vs FIR
  results/figures/eq_group_delay.png          group delay of IIR and FIR

Error definitions (all in dB, absolute value):
  * at band centres: response at the 10 centre frequencies vs the slider values
  * over the range:  response vs the target curve (sliders joined on a log
    axis, see dsp.eq.target_response_db) on 1000 points from 31.25 Hz to 16 kHz
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

if __package__ in (None, ""):  # also allow "python analysis/eq_accuracy.py"
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")  # only save files, never open a window
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import group_delay

from analysis.plot_style import COLORS, INK, INK_SECONDARY, apply_style, freq_axis, save_figure
from dsp.chain import load_presets
from dsp.common import FS, Processor
from dsp.eq import BAND_FREQS, N_BANDS, GraphicEQ, peaking_sos, target_response_db
from dsp.eq_fir import FIRGraphicEQ, design_fir
from tests.signals import stereo, white_noise

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
FREQS = np.geomspace(20.0, 20000.0, 2000)                       # plotting grid
RANGE = np.geomspace(BAND_FREQS[0], BAND_FREQS[-1], 1000)        # error grid
FIR_LENGTHS = (1025, 4097)
BLOCK = 512

# Colour follows the method in every figure.
METHOD_COLORS = {
    "IIR (correction)": COLORS[0],
    "IIR (no correction)": COLORS[1],
    "FIR 1025": COLORS[2],
    "FIR 4097": COLORS[3],
}


# ------------------------------------------------------------ test settings

def preset_gains(preset: dict[str, float]) -> np.ndarray:
    """Slider values of a preset as an array of 10 band gains (dB)."""
    return np.array([preset.get(f"eq.band_{i}_gain_db", 0.0) for i in range(N_BANDS)])


def test_settings() -> dict[str, tuple[str, np.ndarray]]:
    """{name: (plot title, 10 slider values in dB)}."""
    presets = load_presets()
    single = np.zeros(N_BANDS)
    single[5] = 12.0
    bass = np.zeros(N_BANDS)
    bass[:3] = 12.0
    rng = np.random.default_rng(7)
    return {
        "single_band": ("Single band +12 dB (1 kHz)", single),
        "bass_boost": ("Bass boost: 31-125 Hz at +12 dB", bass),
        "alternating": ("Alternating ±12 dB", np.where(np.arange(N_BANDS) % 2 == 0, 12.0, -12.0)),
        "rock": ("Preset “Rock”", preset_gains(presets["Rock"])),
        "vocal": ("Preset “Vocal”", preset_gains(presets["Vocal"])),
        "random": ("Random settings (seed 7)", np.round(rng.uniform(-12, 12, N_BANDS), 1)),
    }


# ------------------------------------------------------- the equalisers

def set_bands(proc: Processor, gains_db: np.ndarray) -> None:
    for i, g in enumerate(gains_db):
        proc.set_param(f"band_{i}_gain_db", g)


def make_iir(gains_db: np.ndarray, correction: int) -> GraphicEQ:
    eq = GraphicEQ()
    set_bands(eq, gains_db)
    eq.set_param("correction", correction)
    eq.reset()
    return eq


def make_fir(gains_db: np.ndarray, numtaps: int) -> FIRGraphicEQ:
    fir = FIRGraphicEQ(numtaps=numtaps)
    set_bands(fir, gains_db)
    fir.reset()
    return fir


def make_methods(gains_db: np.ndarray) -> dict[str, Processor]:
    methods: dict[str, Processor] = {
        "IIR (no correction)": make_iir(gains_db, 0),
        "IIR (correction)": make_iir(gains_db, 1),
    }
    for n in FIR_LENGTHS:
        methods[f"FIR {n}"] = make_fir(gains_db, n)
    return methods


# ------------------------------------------------------------------ metrics

def errors_db(proc: Processor, gains_db: np.ndarray) -> dict[str, float]:
    """Max / mean absolute error at the band centres and over the whole range."""
    centre = np.abs(proc.frequency_response(BAND_FREQS) - gains_db)
    whole = np.abs(proc.frequency_response(RANGE) - target_response_db(RANGE, gains_db))
    return {"centre_max_db": centre.max(), "centre_mean_db": centre.mean(),
            "range_max_db": whole.max(), "range_mean_db": whole.mean()}


def group_delay_ms(proc: Processor, freqs: np.ndarray) -> np.ndarray:
    """Group delay in ms. FIR: constant (L-1)/2 samples. IIR: sum over the 10 biquads."""
    if isinstance(proc, FIRGraphicEQ):
        return np.full(len(freqs), proc.delay_ms)
    sos = peaking_sos(BAND_FREQS, proc.filter_gains_db(), proc.get_param("q"), proc.fs)
    samples = sum(group_delay((s[:3], s[3:]), w=freqs, fs=proc.fs)[1] for s in sos)
    return 1000.0 * samples / proc.fs


def filter_order(proc: Processor) -> int:
    """IIR: 10 biquads x order 2. FIR: numtaps - 1."""
    return proc.numtaps - 1 if isinstance(proc, FIRGraphicEQ) else 2 * N_BANDS


def mults_per_sample(proc: Processor) -> int:
    """Multiplications per output sample and channel in direct form.

    Biquad: 5 (b0, b1, b2, a1, a2). FIR: one per coefficient (the FFT
    implementation used here needs far fewer, see the measured time).
    """
    return proc.numtaps if isinstance(proc, FIRGraphicEQ) else 5 * N_BANDS


def time_per_block_us(proc: Processor, block: int = BLOCK, repeats: int = 3) -> float:
    """Average processing time of one stereo block (best of ``repeats`` runs)."""
    x = stereo(white_noise(2.0, seed=3))
    blocks = [x[i:i + block] for i in range(0, len(x) - block + 1, block)]
    best = np.inf
    for _ in range(repeats):
        proc.reset()
        t0 = time.perf_counter()
        for b in blocks:
            proc.process(b)
        best = min(best, (time.perf_counter() - t0) / len(blocks))
    return 1e6 * best


def update_time_us(proc: Processor, gains_db: np.ndarray, repeats: int = 50) -> float:
    """Time to recompute the filter after a slider move (correction / FIR redesign)."""
    if isinstance(proc, FIRGraphicEQ):
        work = lambda: design_fir(gains_db, proc.numtaps, proc.fs)
    else:
        work = lambda: peaking_sos(BAND_FREQS, proc.filter_gains_db(), proc.get_param("q"), proc.fs)
    t0 = time.perf_counter()
    for _ in range(repeats):
        work()
    return 1e6 * (time.perf_counter() - t0) / repeats


# ------------------------------------------------------------------- tables

def write_csv(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
    return path


def correction_table() -> list[dict]:
    """Error of the IIR EQ without and with band interaction correction."""
    rows = []
    for name, (_, gains) in test_settings().items():
        for correction in (0, 1):
            eq = make_iir(gains, correction)
            rows.append({"setting": name, "correction": correction, **errors_db(eq, gains),
                         "max_filter_gain_db": float(np.max(np.abs(eq.filter_gains_db())))})
    return rows


def comparison_table() -> list[dict]:
    """IIR vs FIR for every setting. Timing is measured once per method (it does
    not depend on the slider values) on the "rock" setting."""
    settings = test_settings()
    timing_methods = make_methods(settings["rock"][1])
    block_s = BLOCK / FS
    timing = {m: time_per_block_us(p) for m, p in timing_methods.items()}
    update = {m: update_time_us(p, settings["rock"][1]) for m, p in timing_methods.items()}

    rows = []
    for name, (_, gains) in settings.items():
        for method, proc in make_methods(gains).items():
            rows.append({
                "setting": name, "method": method,
                "order": filter_order(proc), "mults_per_sample": mults_per_sample(proc),
                **errors_db(proc, gains),
                "group_delay_max_ms": float(np.max(group_delay_ms(proc, RANGE))),
                "group_delay_median_ms": float(np.median(group_delay_ms(proc, RANGE))),
                "time_per_block_us": timing[method],
                "rtf": timing[method] * 1e-6 / block_s,
                "update_us": update[method],
            })
    return rows


def print_table(rows: list[dict], columns: list[str]) -> None:
    print("  ".join(f"{c:>20}" for c in columns))
    for row in rows:
        cells = [f"{row[c]:>20.3f}" if isinstance(row[c], float) else f"{row[c]!s:>20}"
                 for c in columns]
        print("  ".join(cells))


# ------------------------------------------------------------------- figures

def plot_target(ax, gains_db: np.ndarray) -> None:
    ax.plot(BAND_FREQS, gains_db, linestyle="--", linewidth=1.0, color=INK,
            marker="o", markersize=5, label="Target (slider values)", zorder=5)


def symmetric_ylim(ax, curves, minimum: float = 6.0) -> None:
    lim = max(minimum, 3.0 * np.ceil((np.max(np.abs(curves)) + 1.0) / 3.0))
    ax.set_ylim(-lim, lim)


def plot_correction(name: str, title: str, gains_db: np.ndarray) -> Path:
    """Target vs IIR response without and with band interaction correction."""
    fig, ax = plt.subplots()
    curves = []
    for correction, method in ((0, "IIR (no correction)"), (1, "IIR (correction)")):
        response = make_iir(gains_db, correction).frequency_response(FREQS)
        curves.append(response)
        ax.plot(FREQS, response, color=METHOD_COLORS[method], linewidth=1.8, label=method)
    plot_target(ax, gains_db)
    symmetric_ylim(ax, curves)
    ax.set_title(title)
    freq_axis(ax)
    fig.legend(loc="outside lower center", ncols=3)
    return save_figure(fig, f"eq_response_{name}")


def plot_correction_errors(rows: list[dict]) -> Path:
    """Grouped bars: max error at the band centres per setting."""
    settings = list(dict.fromkeys(r["setting"] for r in rows))
    x = np.arange(len(settings))
    fig, ax = plt.subplots()
    for offset, (correction, method) in zip((-0.2, 0.2), ((0, "IIR (no correction)"),
                                                          (1, "IIR (correction)"))):
        values = [next(r["centre_max_db"] for r in rows
                       if r["setting"] == s and r["correction"] == correction) for s in settings]
        bars = ax.bar(x + offset, values, width=0.36, color=METHOD_COLORS[method], label=method)
        # Corrected errors are tiny (bars invisible), so write every value on top.
        fmt = "{:.3f}" if correction else "{:.2f}"
        ax.bar_label(bars, labels=[fmt.format(v) for v in values], padding=2,
                     fontsize=8, color=INK_SECONDARY)
    ax.set_xticks(x, [s.replace("_", " ") for s in settings])
    ax.set_ylabel("Max error at band centres (dB)")
    ax.set_title("Band interaction correction")
    ax.grid(axis="x", visible=False)
    fig.legend(loc="outside lower center", ncols=2)
    return save_figure(fig, "eq_correction_errors")


def plot_iir_vs_fir(name: str, title: str, gains_db: np.ndarray) -> Path:
    fig, ax = plt.subplots()
    curves = []
    for method, proc in make_methods(gains_db).items():
        if method == "IIR (no correction)":
            continue
        response = proc.frequency_response(FREQS)
        curves.append(response)
        ax.plot(FREQS, response, color=METHOD_COLORS[method], linewidth=1.6, label=method)
    plot_target(ax, gains_db)
    symmetric_ylim(ax, curves)
    ax.set_title(f"IIR vs FIR: {title}")
    freq_axis(ax)
    fig.legend(loc="outside lower center", ncols=4)
    return save_figure(fig, f"eq_iir_vs_fir_{name}")


def plot_group_delay(name: str, gains_db: np.ndarray) -> Path:
    fig, ax = plt.subplots()
    lowest = 0.0
    for method, proc in make_methods(gains_db).items():
        if method == "IIR (no correction)":
            continue
        delay = group_delay_ms(proc, FREQS)
        lowest = min(lowest, float(delay.min()))
        ax.plot(FREQS, delay, color=METHOD_COLORS[method], linewidth=1.6, label=method)
    # Linear axis on purpose: the IIR delay is ~0 at most frequencies and can
    # even be negative near a band edge; a log axis would hide that.
    ax.set_ylim(np.floor(lowest) - 1.0, 50)
    ax.set_title(f"Group delay ({name.replace('_', ' ')} setting)")
    freq_axis(ax, ylabel="Group delay (ms)")
    fig.legend(loc="outside lower center", ncols=3)
    return save_figure(fig, "eq_group_delay")


# ---------------------------------------------------------------------- main

def main() -> None:
    apply_style()
    settings = test_settings()

    print("\n== Band interaction correction (IIR) ==")
    corr_rows = correction_table()
    print_table(corr_rows, ["setting", "correction", "centre_max_db", "centre_mean_db",
                            "range_max_db", "range_mean_db"])
    print("saved", write_csv(RESULTS_DIR / "eq_correction.csv", corr_rows))

    print("\n== IIR vs FIR ==")
    comp_rows = comparison_table()
    print_table(comp_rows, ["setting", "method", "centre_max_db", "range_max_db",
                            "group_delay_max_ms", "group_delay_median_ms",
                            "time_per_block_us", "update_us"])
    print("saved", write_csv(RESULTS_DIR / "eq_comparison.csv", comp_rows))

    print("\n== Figures ==")
    for name, (title, gains) in settings.items():
        print("saved", plot_correction(name, title, gains))
    print("saved", plot_correction_errors(corr_rows))
    for name in ("alternating", "rock"):
        print("saved", plot_iir_vs_fir(name, *settings[name]))
    print("saved", plot_group_delay("rock", settings["rock"][1]))


if __name__ == "__main__":
    main()
