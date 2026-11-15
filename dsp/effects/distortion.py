"""Distortion: tanh soft clipping followed by a first-order low-pass tone filter.

    u[n] = tanh(g * x[n]),               g = 10^(drive_db / 20)
    t[n] = (1 - a) * u[n] + a * t[n-1],  a = exp(-2*pi*tone_hz / fs)
    y[n] = level * ((1 - mix) * x[n] + mix * t[n])

Why tanh is "soft" clipping: for small inputs tanh(v) ~ v (clean), and it
bends smoothly towards +-1 instead of cutting off with a sharp corner like
hard clipping (min/max). A smooth curve creates mostly low, odd harmonics
that fall off quickly; a sharp corner creates strong high harmonics that
sound harsh (and alias). More drive pushes the signal further into the bend.

Clipping creates many new high harmonics; the tone low-pass tames them.

Output bound: |tanh| <= 1 and the low-pass has positive coefficients that sum
to 1, so |t| <= 1. With |x| <= 1 the mix is also within +-1, and the output
never exceeds ``level``.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from dsp.common import FS, N_CHANNELS, ParamSmoother, ParamSpec, Processor, db_to_lin


class Distortion(Processor):
    name = "distortion"

    @classmethod
    def param_specs(cls) -> list[ParamSpec]:
        return [
            ParamSpec("drive_db", 0.0, 40.0, 12.0, "dB", "Drive"),
            ParamSpec("tone_hz", 500.0, 12000.0, 4000.0, "Hz", "Tone"),
            ParamSpec("mix", 0.0, 1.0, 1.0, "", "Mix"),
            ParamSpec("level_db", -24.0, 0.0, -6.0, "dB", "Level"),
        ]

    def __init__(self, fs: int = FS, n_channels: int = N_CHANNELS):
        super().__init__(fs, n_channels)
        self._smoothers = {s.name: ParamSmoother(s.default, fs) for s in self.param_specs()}
        self._zi = np.zeros((1, n_channels))
        self.reset()

    def on_param_change(self, name: str, value: float) -> None:
        self._smoothers[name].set_target(value)

    def reset(self) -> None:
        for name, smoother in self._smoothers.items():
            smoother.reset(self._params[name])
        self._zi = np.zeros((1, self.n_channels))

    def _process(self, x: np.ndarray) -> np.ndarray:
        n = x.shape[0]
        p = {name: s.next_block(n) for name, s in self._smoothers.items()}
        drive = db_to_lin(p["drive_db"])[:, np.newaxis]
        u = np.tanh(drive * x)                                     # soft clipping
        a = np.exp(-2.0 * np.pi * p["tone_hz"][-1] / self.fs)      # tone: once per block
        t, self._zi = lfilter([1.0 - a], [1.0, -a], u, axis=0, zi=self._zi)
        mix = p["mix"][:, np.newaxis]
        level = db_to_lin(p["level_db"])[:, np.newaxis]
        return level * ((1.0 - mix) * x + mix * t)
