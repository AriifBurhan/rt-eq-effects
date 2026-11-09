"""Shared, deterministic test signals (README section 11).

Every function returns ``float32``. The generators return mono signals of
shape ``(N,)``; use :func:`stereo` to turn them into a ``(N, C)`` block.
"""
from __future__ import annotations

import numpy as np

from dsp.common import DTYPE, FS, N_CHANNELS


def _n_samples(dur: float, fs: int) -> int:
    """Number of samples in ``dur`` seconds (at least 1)."""
    return max(1, int(round(dur * fs)))


def impulse(n: int, amp: float = 1.0) -> np.ndarray:
    """Unit impulse: ``amp`` at sample 0, zeros elsewhere (length ``n``)."""
    x = np.zeros(n, dtype=DTYPE)
    x[0] = amp
    return x


def sine(freq: float, dur: float, amp: float = 0.5, fs: int = FS) -> np.ndarray:
    """Sine wave x[n] = amp * sin(2*pi*freq*n/fs), starting at phase 0."""
    t = np.arange(_n_samples(dur, fs), dtype=np.float64) / fs
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(DTYPE)


def sweep(f0: float = 20.0, f1: float = 20000.0, dur: float = 5.0,
          amp: float = 0.5, fs: int = FS) -> np.ndarray:
    """Exponential (logarithmic) sine sweep from f0 to f1 Hz.

    The instantaneous frequency is f(t) = f0 * (f1/f0)^(t/T), so every octave
    gets the same amount of time. Integrating 2*pi*f(t) gives the phase:

        phi(t) = 2*pi * f0 * T / ln(f1/f0) * (exp(t/T * ln(f1/f0)) - 1)
    """
    n = _n_samples(dur, fs)
    t = np.arange(n, dtype=np.float64) / fs
    k = np.log(f1 / f0)
    phase = 2.0 * np.pi * f0 * dur / k * (np.exp(t / dur * k) - 1.0)
    return (amp * np.sin(phase)).astype(DTYPE)


def white_noise(dur: float, seed: int = 0, amp: float = 0.5, fs: int = FS) -> np.ndarray:
    """Uniform white noise in [-amp, amp]. Same seed -> same signal."""
    rng = np.random.default_rng(seed)
    return rng.uniform(-amp, amp, _n_samples(dur, fs)).astype(DTYPE)


def stereo(x: np.ndarray, n_channels: int = N_CHANNELS) -> np.ndarray:
    """Copy a mono signal into every channel: shape (N,) -> (N, n_channels)."""
    x = np.asarray(x, dtype=DTYPE).reshape(-1, 1)
    return np.repeat(x, n_channels, axis=1)
