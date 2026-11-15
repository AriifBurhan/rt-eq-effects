"""Effect analysis (material for the report section "Audio Effects").

Run from the project root:

    python -m analysis.effects_ir --file audio/test.wav
    python -m analysis.effects_ir                  # synthetic music if no file is given

Produces:
  results/figures/effects_ir_<effect>.png           impulse response (echo, chorus, flanger, reverb)
  results/figures/effects_distortion_curve.png      tanh transfer curve + a sine before/after
  results/figures/effects_spectrogram_<effect>.png  music before / after the effect
  results/figures/effects_reverb_edc.png            energy decay curves (Schroeder integration)
  results/reverb_rt60.csv                           set vs measured RT60
  results/effects_timing.csv                        processing time of one 512-sample stereo block
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

if __package__ in (None, ""):  # also allow "python analysis/effects_ir.py"
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import spectrogram

from analysis.plot_style import COLORS, INK_SECONDARY, apply_style, save_figure
from dsp.common import DTYPE, FS, Processor, db_to_lin
from dsp.effects.distortion import Distortion
from dsp.effects.echo import Echo
from dsp.effects.modulation import Chorus, Flanger
from dsp.effects.reverb import SchroederReverb, energy_decay_db, measure_rt60
from offline import read_audio
from tests.signals import impulse, sine, stereo

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
EFFECTS = {"echo": Echo, "chorus": Chorus, "flanger": Flanger,
           "reverb": SchroederReverb, "distortion": Distortion}
RT60_SETTINGS = (0.5, 1.0, 1.5, 2.5, 4.0)
DAMPINGS = (0.0, 0.3, 0.7)


def make(cls, **params) -> Processor:
    proc = cls()
    for name, value in params.items():
        proc.set_param(name, value)
    proc.reset()
    return proc


def process(proc: Processor, x: np.ndarray, block: int = 512) -> np.ndarray:
    return np.concatenate([proc.process(x[i:i + block]) for i in range(0, len(x), block)])


def synthetic_music(dur: float = 6.0) -> np.ndarray:
    """Chords (harmonic tones) plus short noise hits: enough to show the effects."""
    rng = np.random.default_rng(11)
    t = np.arange(int(dur * FS)) / FS
    x = np.zeros_like(t)
    chords = [(220.0, 277.2, 329.6), (196.0, 246.9, 293.7), (174.6, 220.0, 261.6)]
    seg = len(t) // len(chords)
    for k, chord in enumerate(chords):
        sl = slice(k * seg, (k + 1) * seg)
        env = np.exp(-1.5 * (t[sl] - t[sl][0]))
        for f in chord:
            for h in range(1, 6):
                x[sl] += env * np.sin(2 * np.pi * f * h * t[sl]) / (h * 6)
    for start in np.arange(0.25, dur, 0.5):                      # "drum" hits
        i = int(start * FS)
        n = int(0.05 * FS)
        x[i:i + n] += 0.4 * rng.standard_normal(n) * np.exp(-np.arange(n) / (0.01 * FS))
    return stereo(0.5 * x / np.max(np.abs(x)))


# ------------------------------------------------------------- figures

def plot_impulse_response(name: str, proc: Processor, dur: float, title: str) -> Path:
    h = process(proc, stereo(impulse(int(dur * FS))))
    t_ms = 1000 * np.arange(len(h)) / FS
    fig, ax = plt.subplots()
    ax.plot(t_ms, h[:, 0], color=COLORS[0], linewidth=0.8, label="Left")
    ax.plot(t_ms, h[:, 1] - 1.2 * np.max(np.abs(h)), color=COLORS[1], linewidth=0.8,
            label="Right (shifted down)")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Amplitude")
    ax.set_title(title)
    ax.set_yticks([])
    fig.legend(loc="outside lower center", ncols=2)
    return save_figure(fig, f"effects_ir_{name}")


def plot_distortion_curve() -> Path:
    fig, (ax_curve, ax_wave) = plt.subplots(1, 2, figsize=(9.0, 4.0))
    v = np.linspace(-1, 1, 500)
    for color, drive in zip(COLORS, (0.0, 12.0, 24.0, 40.0)):
        ax_curve.plot(v, np.tanh(db_to_lin(drive) * v), color=color, label=f"drive {drive:.0f} dB")
    ax_curve.plot(v, np.clip(3.98 * v, -1, 1), color=INK_SECONDARY, linestyle="--", linewidth=1.0,
                  label="hard clip (12 dB)")
    ax_curve.set_xlabel("Input")
    ax_curve.set_ylabel("Output (before tone, mix, level)")
    ax_curve.set_title("tanh soft clipping")
    ax_curve.legend(loc="lower right")

    x = stereo(sine(220.0, 0.05, amp=0.8))
    y = process(make(Distortion, drive_db=12.0, level_db=0.0, tone_hz=12000.0), x)
    t_ms = 1000 * np.arange(len(x)) / FS
    ax_wave.plot(t_ms, x[:, 0], color=INK_SECONDARY, linewidth=1.0, label="Input (220 Hz)")
    ax_wave.plot(t_ms, y[:, 0], color=COLORS[0], label="Output (drive 12 dB)")
    ax_wave.set_xlim(0, 20)
    ax_wave.set_xlabel("Time (ms)")
    ax_wave.set_ylabel("Amplitude")
    ax_wave.set_ylim(-1.1, 1.45)
    ax_wave.set_title("Sine before / after")
    ax_wave.legend(loc="upper center", ncols=2)
    return save_figure(fig, "effects_distortion_curve")


def plot_spectrogram(name: str, x: np.ndarray, y: np.ndarray) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.0), sharey=True)
    for ax, sig, title in zip(axes, (x, y), ("Before", f"After {name}")):
        f, t, s = spectrogram(sig[:, 0], fs=FS, nperseg=2048, noverlap=1536)
        keep = f >= 30
        mesh = ax.pcolormesh(t, f[keep], 10 * np.log10(s[keep] + 1e-12), shading="auto",
                             cmap="magma", vmin=-110, vmax=-30)
        ax.set_yscale("log")
        ax.set_ylim(30, 20000)
        ax.set_xlabel("Time (s)")
        ax.set_title(title)
        ax.grid(False)
    axes[0].set_ylabel("Frequency (Hz)")
    fig.colorbar(mesh, ax=axes, label="Power (dB)")
    return save_figure(fig, f"effects_spectrogram_{name}")


def rt60_table() -> tuple[list[dict], Path]:
    """Set vs measured RT60 for several damping values, plus the decay curves."""
    rows = []
    fig, ax = plt.subplots()
    for rt60 in RT60_SETTINGS:
        for damping in DAMPINGS:
            reverb = make(SchroederReverb, rt60_s=rt60, damping=damping, mix=1.0)
            h = process(reverb, stereo(impulse(int(FS * (1.5 * rt60 + 1.0)))), block=4096)
            measured = [measure_rt60(h[:, ch]) for ch in range(2)]
            rows.append({"rt60_set_s": rt60, "damping": damping,
                         "rt60_left_s": measured[0], "rt60_right_s": measured[1],
                         "error_pct": 100 * (np.mean(measured) / rt60 - 1)})
            if damping == 0.0:
                edc = energy_decay_db(h[:, 0])
                ax.plot(np.arange(len(edc)) / FS, edc, label=f"RT60 = {rt60} s")
    ax.axhline(-60, color=INK_SECONDARY, linestyle="--", linewidth=1.0)
    ax.set_ylim(-80, 2)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Energy decay (dB)")
    ax.set_title("Reverb energy decay curves (damping 0)")
    fig.legend(loc="outside lower center", ncols=5)
    return rows, save_figure(fig, "effects_reverb_edc")


def timing_table(block: int = 512, repeats: int = 400) -> list[dict]:
    """Processing time of one stereo block at the default settings."""
    x = synthetic_music(dur=block * repeats / FS + 0.1)
    rows = []
    for name, cls in EFFECTS.items():
        proc = make(cls)
        times = []
        for i in range(repeats):
            b = x[i * block:(i + 1) * block]
            t0 = time.perf_counter()
            proc.process(b)
            times.append(time.perf_counter() - t0)
        times_ms = 1000 * np.array(times)
        rows.append({"effect": name, "median_ms": float(np.median(times_ms)),
                     "mean_ms": float(times_ms.mean()), "max_ms": float(times_ms.max()),
                     "rtf_mean": float(times_ms.mean() / (1000 * block / FS))})
    return rows


def write_csv(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
    return path


def print_rows(rows: list[dict]) -> None:
    print("  ".join(f"{k:>12}" for k in rows[0]))
    for r in rows:
        print("  ".join(f"{v:>12.3f}" if isinstance(v, float) else f"{v!s:>12}" for v in r.values()))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Impulse responses, spectrograms and RT60 of the effects.")
    p.add_argument("--file", default=None, help="music file for the spectrograms")
    p.add_argument("--seconds", type=float, default=8.0, help="length of the music excerpt")
    args = p.parse_args(argv)
    apply_style()

    print("== Impulse responses ==")
    print("saved", plot_impulse_response("echo", make(Echo), 1.5, "Echo: 350 ms, feedback 0.35, mix 0.3"))
    print("saved", plot_impulse_response("chorus", make(Chorus, mix=1.0), 0.05, "Chorus (wet only): 20-23 ms"))
    print("saved", plot_impulse_response("flanger", make(Flanger, mix=1.0), 0.05,
                                         "Flanger (wet only): 1-3 ms, feedback 0.5"))
    print("saved", plot_impulse_response("reverb", make(SchroederReverb, mix=1.0), 2.0,
                                         "Schroeder reverb (wet only): RT60 1.5 s"))
    print("saved", plot_distortion_curve())

    print("\n== Spectrograms ==")
    music = read_audio(args.file)[:int(args.seconds * FS)] if args.file else synthetic_music()
    music = music.astype(DTYPE)
    for name, cls in EFFECTS.items():
        print("saved", plot_spectrogram(name, music, process(make(cls), music)))

    print("\n== Reverb RT60 (set vs measured) ==")
    rows, fig_path = rt60_table()
    print_rows(rows)
    print("saved", write_csv(RESULTS_DIR / "reverb_rt60.csv", rows))
    print("saved", fig_path)

    print("\n== Processing time per 512-sample stereo block ==")
    timing = timing_table()
    print_rows(timing)
    print("saved", write_csv(RESULTS_DIR / "effects_timing.csv", timing))


if __name__ == "__main__":
    main()
