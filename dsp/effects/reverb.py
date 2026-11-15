"""Schroeder reverberator: 4 parallel comb filters + 2 series all-pass filters.

Why this structure (Schroeder, 1962)
-------------------------------------
* A feedback comb filter  v[n] = x[n] + g * v[n - d]  repeats the input every
  d samples, each time g times quieter: an exponentially decaying train of
  echoes, like sound bouncing between two walls. Four combs with mutually
  prime delays (1557, 1617, 1491, 1422 samples ~ 32-37 ms) never line up,
  so together they give a dense pattern of echoes instead of one flutter.
* An all-pass filter  y[n] = -g x[n] + v[n - d],  v[n] = x[n] + g v[n - d]
  has a flat magnitude response (it does not colour the sound) but smears
  every echo into many smaller ones: it adds *diffusion* (echo density).

RT60 and the comb gains
-----------------------
RT60 is the time in which the reverb tail decays by 60 dB. One trip around a
comb takes d/fs seconds and multiplies the level by g, i.e. adds
20 log10(g) dB. Requiring -60 dB after RT60 seconds:

    20 log10(g) * RT60 * fs / d = -60   =>   g = 10^(-3 d / (fs * RT60))

Damping: a first-order low-pass inside each comb's feedback loop,
    f[n] = (1 - damping) * v_out[n] + damping * f[n - 1],
makes high frequencies die out faster, like absorption by air and walls.

Stereo: the right channel uses the same structure with every delay 23
samples longer, so the two tails are uncorrelated and sound wide.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from dsp.common import FS, N_CHANNELS, ParamSmoother, ParamSpec, Processor

COMB_DELAYS = (1557, 1617, 1491, 1422)    # samples at 44.1 kHz
ALLPASS_DELAYS = (225, 556)
ALLPASS_GAIN = 0.7
STEREO_SPREAD = 23                        # extra delay (samples) per channel


def comb_gain(delay: int, rt60_s: float, fs: int = FS) -> float:
    """g = 10^(-3 d / (fs RT60)): -60 dB after RT60 seconds."""
    return 10.0 ** (-3.0 * delay / (fs * rt60_s))


class _Line:
    """Single-channel circular buffer with an integer delay."""

    def __init__(self, delay: int):
        self.delay = delay
        self.buf = np.zeros(delay)
        self.pos = 0

    def reset(self) -> None:
        self.buf[:] = 0.0
        self.pos = 0

    def read(self, n: int) -> np.ndarray:
        """v[k - delay] for the next n (<= delay) samples."""
        return self.buf[(self.pos + np.arange(n)) % self.delay]

    def write(self, v: np.ndarray) -> None:
        self.buf[(self.pos + np.arange(len(v))) % self.delay] = v
        self.pos = (self.pos + len(v)) % self.delay


class _Comb:
    """Feedback comb with a one-pole low-pass (damping) in the loop."""

    def __init__(self, delay: int):
        self.line = _Line(delay)
        self.lp_state = np.zeros(1)

    def reset(self) -> None:
        self.line.reset()
        self.lp_state = np.zeros(1)

    def process(self, x: np.ndarray, g: float, damping: float) -> np.ndarray:
        out = np.empty_like(x)
        d = self.line.delay
        for a in range(0, len(x), d):          # chunks of <= d samples: reads are all in the past
            b = min(len(x), a + d)
            v_out = self.line.read(b - a)       # v[n - d]
            # f[n] = (1 - damping) v_out[n] + damping f[n-1]
            f, self.lp_state = lfilter([1.0 - damping], [1.0, -damping], v_out, zi=self.lp_state)
            self.line.write(x[a:b] + g * f)     # v[n] = x[n] + g f[n]
            out[a:b] = v_out
        return out


class _AllPass:
    """Schroeder all-pass: v[n] = x[n] + g v[n-d],  y[n] = -g v[n] + v[n-d]."""

    def __init__(self, delay: int, gain: float = ALLPASS_GAIN):
        self.line = _Line(delay)
        self.g = gain

    def reset(self) -> None:
        self.line.reset()

    def process(self, x: np.ndarray) -> np.ndarray:
        out = np.empty_like(x)
        d = self.line.delay
        for a in range(0, len(x), d):
            b = min(len(x), a + d)
            v_old = self.line.read(b - a)       # v[n - d]
            v = x[a:b] + self.g * v_old
            self.line.write(v)
            out[a:b] = -self.g * v + v_old
        return out


class SchroederReverb(Processor):
    name = "reverb"

    @classmethod
    def param_specs(cls) -> list[ParamSpec]:
        return [
            ParamSpec("rt60_s", 0.2, 5.0, 1.5, "s", "RT60"),
            ParamSpec("damping", 0.0, 1.0, 0.3, "", "Damping"),
            ParamSpec("mix", 0.0, 1.0, 0.25, "", "Mix"),
        ]

    def __init__(self, fs: int = FS, n_channels: int = N_CHANNELS):
        super().__init__(fs, n_channels)
        scale = fs / 44100.0
        self._combs, self._allpasses = [], []
        for ch in range(n_channels):
            spread = STEREO_SPREAD * ch
            self._combs.append([_Comb(int(d * scale) + spread) for d in COMB_DELAYS])
            self._allpasses.append([_AllPass(int(d * scale) + spread) for d in ALLPASS_DELAYS])
        self._smoothers = {s.name: ParamSmoother(s.default, fs) for s in self.param_specs()}
        self.reset()

    def on_param_change(self, name: str, value: float) -> None:
        self._smoothers[name].set_target(value)

    def reset(self) -> None:
        for name, smoother in self._smoothers.items():
            smoother.reset(self._params[name])
        for filters in self._combs + self._allpasses:
            for f in filters:
                f.reset()

    def _wet_channel(self, x: np.ndarray, ch: int, rt60: float, damping: float) -> np.ndarray:
        """Combs in parallel (averaged), then the all-passes in series."""
        combs = self._combs[ch]
        wet = sum(c.process(x, comb_gain(c.line.delay, rt60, self.fs), damping) for c in combs)
        wet = wet / len(combs)
        for ap in self._allpasses[ch]:
            wet = ap.process(wet)
        return wet

    def _process(self, x: np.ndarray) -> np.ndarray:
        n = x.shape[0]
        # RT60 and damping set filter coefficients: updated once per block
        # (value at the end of the block). Mix is smoothed per sample.
        rt60 = self._smoothers["rt60_s"].next_block(n)[-1]
        damping = self._smoothers["damping"].next_block(n)[-1]
        mix = self._smoothers["mix"].next_block(n)[:, np.newaxis]
        xd = x.astype(np.float64)
        wet = np.column_stack([self._wet_channel(xd[:, ch], ch, rt60, damping)
                               for ch in range(self.n_channels)])
        return (1.0 - mix) * x + mix * wet


def energy_decay_db(ir: np.ndarray) -> np.ndarray:
    """Schroeder backward integration: E(t) = sum_{k >= t} h[k]^2, in dB re E(0)."""
    energy = np.cumsum(ir[::-1].astype(np.float64) ** 2)[::-1]
    return 10.0 * np.log10(np.maximum(energy / energy[0], 1e-300))


def measure_rt60(ir: np.ndarray, fs: int = FS, top_db: float = -5.0, bottom_db: float = -35.0) -> float:
    """RT60 from an impulse response (T30 method).

    A straight line is fitted to the energy decay curve between -5 and -35 dB
    and extended to -60 dB: RT60 = -60 / slope.
    """
    edc = energy_decay_db(ir)
    sel = (edc <= top_db) & (edc >= bottom_db)
    t = np.arange(len(ir))[sel] / fs
    slope = np.polyfit(t, edc[sel], 1)[0]           # dB per second (negative)
    return -60.0 / slope
