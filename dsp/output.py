"""OutputStage: output gain + peak limiter, the last module of the chain.

README section 7: the EQ can boost by up to +12 dB and no module clips, so
this limiter is the only thing that keeps the signal below 0 dBFS.

Limiter (per channel, as every module processes channels independently):

    p[n]   = |x[n]|                                  instantaneous peak
    env[n] = max(p[n], r * env[n-1])                 peak envelope
    g[n]   = min(1, c / env[n])                      gain, c = ceiling = 10^(-1/20)
    y[n]   = g[n] * x[n]

* Attack is instantaneous: as soon as a sample is louder than the ceiling,
  env jumps up to it. Without look-ahead this is the only way to guarantee
  |y| <= c (an attack time > 0 would let the first samples of a transient
  through above the ceiling).
* Release is slow: after the peak, env decays with time constant
  RELEASE_MS (r = exp(-1 / (fs * RELEASE_MS/1000))), so the gain recovers
  smoothly instead of following every waveform peak (which would distort).

Since env[n] >= |x[n]|, |y[n]| = |x[n]| * c / env[n] <= c always holds.
"""
from __future__ import annotations

import numpy as np

from dsp.common import FS, N_CHANNELS, ParamSmoother, ParamSpec, Processor, db_to_lin

CEILING_DB = -1.0
RELEASE_MS = 100.0


def peak_envelope(p: np.ndarray, env_prev: np.ndarray, r: float) -> np.ndarray:
    """env[n] = max(p[n], r * env[n-1]) for a whole block, without a Python loop.

    Unrolling the recursion gives a running maximum of decayed peaks:

        env[n] = max(env_prev * r^n, max_{k<=n} p[k] * r^(n-k)),   n, k = 1..N
               = r^n * max(env_prev, max_{k<=n} p[k] * r^(-k))

    The running maximum is ``np.maximum.accumulate``. It is computed with
    logarithms, because r^(-k) would overflow for very long blocks.
    """
    n = np.arange(1, p.shape[0] + 1, dtype=np.float64)[:, np.newaxis]   # (N, 1)
    log_r = np.log(r)
    with np.errstate(divide="ignore"):          # log(0) = -inf is fine here
        log_p = np.log(p)
        log_prev = np.log(env_prev)[np.newaxis, :]
    running = np.maximum.accumulate(log_p - n * log_r, axis=0)
    return np.exp(n * log_r + np.maximum(log_prev, running))


class OutputStage(Processor):
    """Output gain (smoothed) followed by a peak limiter with a -1 dBFS ceiling."""

    name = "output"

    @classmethod
    def param_specs(cls) -> list[ParamSpec]:
        return [
            ParamSpec("gain_db", -24.0, 12.0, 0.0, "dB", "Output gain"),
            ParamSpec("limiter", 0.0, 1.0, 1.0, "", "Limiter"),
        ]

    def __init__(self, fs: int = FS, n_channels: int = N_CHANNELS):
        super().__init__(fs, n_channels)
        self.ceiling = float(db_to_lin(CEILING_DB))                    # 0.891
        self._release = float(np.exp(-1.0 / (fs * RELEASE_MS / 1000.0)))
        self._gain = ParamSmoother(self._target_gain(), fs)
        self._env = np.zeros(n_channels)
        self.reset()

    def _target_gain(self) -> float:
        return float(db_to_lin(self._params["gain_db"]))

    def on_param_change(self, name: str, value: float) -> None:
        """GUI thread: move the gain target. 'limiter' is read in _process."""
        if name == "gain_db":
            self._gain.set_target(self._target_gain())

    def reset(self) -> None:
        self._gain.reset(self._target_gain())
        self._env = np.zeros(self.n_channels)

    def _process(self, x: np.ndarray) -> np.ndarray:
        y = x * self._gain.next_block(x.shape[0])[:, np.newaxis]       # output gain
        if self._params["limiter"] < 0.5:
            self._env = np.zeros(self.n_channels)  # start fresh when switched on again
            return y
        env = peak_envelope(np.abs(y), self._env, self._release)        # (N, C)
        self._env = env[-1].copy()
        # Gain 1 while the envelope is below the ceiling, c/env above it.
        return y * (self.ceiling / np.maximum(env, self.ceiling))

    def gain_reduction_db(self) -> np.ndarray:
        """Current gain reduction per channel in dB (<= 0), e.g. for a GUI meter."""
        return 20.0 * np.log10(self.ceiling / np.maximum(self._env, self.ceiling))
