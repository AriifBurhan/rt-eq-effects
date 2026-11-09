"""Linear-phase FIR graphic equalizer, for the offline comparison with the IIR EQ.

Not part of the real-time chain: its delay of (numtaps - 1) / 2 samples
(11.6 ms for 1025 taps, 46.4 ms for 4097 taps) is the price of linear phase.

Design: the target curve (slider values joined on a log-frequency axis, see
``dsp.eq.target_response_db``) is sampled on a frequency grid and turned into
an impulse response with the window method (``scipy.signal.firwin2``):

    1. desired magnitude D(f) on a dense uniform grid 0 ... fs/2
    2. h_ideal = inverse FFT of D (zero phase, infinitely long)
    3. shift by (numtaps-1)/2 samples and multiply by a Hamming window

The result is symmetric, h[n] = h[numtaps-1-n], which gives exactly linear
phase: every frequency is delayed by the same (numtaps-1)/2 samples.

Processing uses FFT convolution with overlap-add: each block is convolved
with h, and the part that "sticks out" past the end of the block (the last
numtaps-1 samples) is kept and added to the start of the next block.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve, firwin2, freqz

from dsp.common import FS, N_CHANNELS, ParamSpec, Processor, db_to_lin, lin_to_db
from dsp.eq import BAND_FREQS, GraphicEQ, N_BANDS, target_response_db

DEFAULT_NUMTAPS = 1025


def design_fir(gains_db, numtaps: int = DEFAULT_NUMTAPS, fs: int = FS) -> np.ndarray:
    """Linear-phase FIR (``numtaps`` coefficients) following the EQ target curve."""
    # Grid: DC, then log-spaced points (dense at low frequencies where the
    # octave bands are narrow in Hz), ending exactly at Nyquist.
    grid = np.concatenate([[0.0], np.geomspace(BAND_FREQS[0] / 4, fs / 2, 1024)])
    gain = db_to_lin(target_response_db(grid, gains_db))
    return firwin2(numtaps, grid, gain, fs=fs, window="hamming")


class FIRGraphicEQ(Processor):
    """Same sliders as GraphicEQ, realised as one long linear-phase FIR filter."""

    name = "eq_fir"

    @classmethod
    def param_specs(cls) -> list[ParamSpec]:
        # Only the 10 band gains: Q and correction belong to the IIR design.
        return [s for s in GraphicEQ.param_specs() if s.name.startswith("band_")]

    def __init__(self, fs: int = FS, n_channels: int = N_CHANNELS,
                 numtaps: int = DEFAULT_NUMTAPS):
        if numtaps < 3 or numtaps % 2 == 0:
            # Odd length = type I FIR: symmetric, and allowed to have a
            # non-zero gain at Nyquist (the 16 kHz band reaches up there).
            raise ValueError("numtaps must be odd and >= 3")
        super().__init__(fs, n_channels)
        self.numtaps = numtaps
        self._h = np.zeros(numtaps)
        self._tail = np.zeros((numtaps - 1, n_channels))
        self._dirty = False
        self.reset()

    @property
    def delay_samples(self) -> int:
        """Group delay of a linear-phase FIR: (numtaps - 1) / 2 samples."""
        return (self.numtaps - 1) // 2

    @property
    def delay_ms(self) -> float:
        return 1000.0 * self.delay_samples / self.fs

    def gains_db(self) -> np.ndarray:
        return np.array([self._params[f"band_{i}_gain_db"] for i in range(N_BANDS)])

    def on_param_change(self, name: str, value: float) -> None:
        """GUI thread: only mark the filter as outdated."""
        self._dirty = True

    def reset(self) -> None:
        self._dirty = False
        self._h = design_fir(self.gains_db(), self.numtaps, self.fs)
        self._tail = np.zeros((self.numtaps - 1, self.n_channels))

    def _process(self, x: np.ndarray) -> np.ndarray:
        if self._dirty:
            # Redesign at the block start (a few ms for long filters: fine
            # offline, one more reason the FIR is not used in real time).
            # Overlap-add naturally cross-fades: the old filter's tail is
            # still added to the first output samples of the new filter.
            self._dirty = False
            self._h = design_fir(self.gains_db(), self.numtaps, self.fs)
        n = x.shape[0]
        # Full convolution of this block: n + numtaps - 1 samples per channel.
        y = fftconvolve(x, self._h[:, np.newaxis], axes=0)
        y[:self.numtaps - 1] += self._tail          # add what the previous blocks left over
        self._tail = y[n:].copy()                   # keep what sticks out past this block
        return y[:n]

    def frequency_response(self, freqs) -> np.ndarray:
        """Magnitude response in dB at ``freqs`` (Hz) of the current filter."""
        freqs = np.atleast_1d(np.asarray(freqs, dtype=np.float64))
        _, h = freqz(design_fir(self.gains_db(), self.numtaps, self.fs), worN=freqs, fs=self.fs)
        return lin_to_db(h)
