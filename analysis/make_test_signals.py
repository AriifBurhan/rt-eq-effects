"""Write a set of test sounds (WAV) for listening tests with the application.

    python -m analysis.make_test_signals            # -> audio/test_signals/
    python -m analysis.make_test_signals --out somewhere/else

Every file is stereo, 44.1 kHz, 16 bit. Levels are kept low (sines at
-12 dBFS peak, noise at -20 dBFS RMS) so an EQ boost does not hit the limiter
at once. Sines fade in and out over 20 ms: a hard start would itself click
and spoil the zipper-noise test.

File                    Use it for
----------------------  -----------------------------------------------------
01_pink_noise.wav       EQ sliders, presets, correction, flanger "jet" sweep
                        (equal energy per octave = per EQ band)
02_white_noise.wav      comparison: sounds bright because the energy per Hz is
                        equal, so the high octaves hold most of it
03_band_steps.wav       one sine per EQ band centre (31 Hz ... 16 kHz), 2 s each:
                        move the slider of the band you hear
04_sweep_20_20k.wav     slow logarithmic sweep: boosted bands swell as it passes
05_sine_1000hz.wav      gain of the 1 kHz band; zipper noise (move sliders fast)
06_sine_440hz.wav       zipper noise / clicks, chorus wobble
07_sine_220hz.wav       distortion: harmonics appear as drive increases
08_sine_63hz.wav        bass band (use headphones: laptop speakers cannot play it)
09_clicks.wav           echo repeats and reverb tail (short hits, then silence)
10_drum_pattern.wav     echo / reverb on a rhythm (kick, snare, hi-hat)
11_sustained_chord.wav  chorus thickening, flanger on a tone, reverb
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import soundfile as sf

from dsp.common import FS, db_to_lin
from dsp.eq import BAND_FREQS

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "audio" / "test_signals"
SINE_PEAK_DB = -12.0
NOISE_RMS_DB = -20.0
FADE_S = 0.02


# ------------------------------------------------------------- helpers

def t_axis(dur: float) -> np.ndarray:
    return np.arange(int(round(dur * FS))) / FS


def fade(x: np.ndarray, seconds: float = FADE_S) -> np.ndarray:
    """Raised-cosine fade in and out, so the file itself does not click."""
    n = min(int(seconds * FS), len(x) // 2)
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(n) / n)
    y = x.copy()
    y[:n] *= ramp
    y[len(y) - n:] *= ramp[::-1]
    return y


def at_rms(x: np.ndarray, rms_db: float) -> np.ndarray:
    return x * db_to_lin(rms_db) / np.sqrt(np.mean(x ** 2))


def at_peak(x: np.ndarray, peak_db: float) -> np.ndarray:
    return x * db_to_lin(peak_db) / np.max(np.abs(x))


def sine(freq: float, dur: float, peak_db: float = SINE_PEAK_DB) -> np.ndarray:
    return fade(db_to_lin(peak_db) * np.sin(2 * np.pi * freq * t_axis(dur)))


# ------------------------------------------------------------- signals

def pink_noise(dur: float, seed: int = 1) -> np.ndarray:
    """White noise shaped to a 1/f power spectrum (-3 dB per octave):
    every octave, i.e. every EQ band, gets the same energy."""
    rng = np.random.default_rng(seed)
    n = int(round(dur * FS))
    spectrum = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / FS)
    spectrum *= 1 / np.sqrt(np.maximum(f, 15.0))       # amplitude ~ 1/sqrt(f)
    spectrum[0] = 0.0                                   # no DC
    return fade(at_rms(np.fft.irfft(spectrum, n), NOISE_RMS_DB))


def white_noise(dur: float, seed: int = 2) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return fade(at_rms(rng.standard_normal(int(round(dur * FS))), NOISE_RMS_DB))


def band_steps(step_s: float = 2.0, gap_s: float = 0.3) -> np.ndarray:
    """One sine at every EQ band centre, low to high, with short gaps."""
    gap = np.zeros(int(gap_s * FS))
    parts = []
    for f in BAND_FREQS:
        parts += [sine(f, step_s), gap]
    return np.concatenate(parts)


def log_sweep(f0: float = 20.0, f1: float = 20000.0, dur: float = 20.0) -> np.ndarray:
    """f(t) = f0 (f1/f0)^(t/T): the same time for every octave."""
    t = t_axis(dur)
    k = np.log(f1 / f0)
    phase = 2 * np.pi * f0 * dur / k * (np.exp(t / dur * k) - 1)
    return fade(db_to_lin(SINE_PEAK_DB) * np.sin(phase))


def clicks(n: int = 8, period_s: float = 1.5, seed: int = 3) -> np.ndarray:
    """Short clap-like noise bursts (8 ms decay) separated by silence."""
    rng = np.random.default_rng(seed)
    x = np.zeros(int(n * period_s * FS))
    burst = int(0.05 * FS)
    env = np.exp(-np.arange(burst) / (0.008 * FS))
    for i in range(n):
        start = int((i * period_s + 0.2) * FS)
        x[start:start + burst] += rng.standard_normal(burst) * env
    return at_peak(x, -6.0)


def drum_pattern(bars: int = 4, bpm: float = 100.0, seed: int = 4) -> np.ndarray:
    """Kick on 1 and 3, snare on 2 and 4, hi-hat on every eighth note."""
    rng = np.random.default_rng(seed)
    beat = 60.0 / bpm
    x = np.zeros(int((bars * 4 * beat + 1.0) * FS))

    def add(start_s: float, sound: np.ndarray) -> None:
        i = int(start_s * FS)
        x[i:i + len(sound)] += sound[:len(x) - i]

    tk = t_axis(0.35)
    kick = np.sin(2 * np.pi * (45 + 90 * np.exp(-tk / 0.03)) * tk) * np.exp(-tk / 0.12)
    ts = t_axis(0.2)
    snare = (0.6 * rng.standard_normal(len(ts)) + 0.5 * np.sin(2 * np.pi * 190 * ts)) * np.exp(-ts / 0.05)
    th = t_axis(0.05)
    hat = np.diff(rng.standard_normal(len(th) + 1)) * np.exp(-th / 0.01) * 0.25
    for b in range(bars * 4):
        add(b * beat, kick if b % 2 == 0 else snare)
        add(b * beat, hat)
        add((b + 0.5) * beat, hat)
    return at_peak(x, -6.0)


def sustained_chord(dur: float = 8.0) -> np.ndarray:
    """A major chord (A3, C#4, E4) with a few harmonics, like a soft organ."""
    t = t_axis(dur)
    x = np.zeros_like(t)
    for f in (220.0, 277.18, 329.63):
        for h in range(1, 6):
            x += np.sin(2 * np.pi * f * h * t) / h
    return fade(at_peak(x, -9.0), 0.2)


SIGNALS = {
    "01_pink_noise": lambda: pink_noise(20.0),
    "02_white_noise": lambda: white_noise(10.0),
    "03_band_steps": band_steps,
    "04_sweep_20_20k": log_sweep,
    "05_sine_1000hz": lambda: sine(1000.0, 10.0),
    "06_sine_440hz": lambda: sine(440.0, 10.0),
    "07_sine_220hz": lambda: sine(220.0, 10.0),
    "08_sine_63hz": lambda: sine(62.5, 10.0),
    "09_clicks": clicks,
    "10_drum_pattern": drum_pattern,
    "11_sustained_chord": sustained_chord,
}


def write_all(out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, make in SIGNALS.items():
        mono = make()
        path = out_dir / f"{name}.wav"
        sf.write(path, np.column_stack([mono, mono]).astype(np.float32), FS, subtype="PCM_16")
        peak = 20 * np.log10(np.max(np.abs(mono)))
        print(f"{path.name:<26} {len(mono) / FS:5.1f} s   peak {peak:6.1f} dBFS")
        paths.append(path)
    return paths


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Write test sounds for listening tests.")
    p.add_argument("--out", default=str(DEFAULT_OUT), help="output folder (default: audio/test_signals)")
    args = p.parse_args(argv)
    paths = write_all(Path(args.out))
    print(f"\n{len(paths)} files in {args.out}")


if __name__ == "__main__":
    main()
