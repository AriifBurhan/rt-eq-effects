"""10-band octave graphic equalizer: a cascade of RBJ peaking biquads.

Each band is one second-order IIR section ("biquad") that boosts or cuts a
bell-shaped region around its centre frequency and leaves the rest of the
spectrum at 0 dB. The 10 sections are run one after another (cascade), so the
total response is the product of the band responses, i.e. their *sum in dB*:

    H(z) = H_0(z) * H_1(z) * ... * H_9(z)
    |H|_dB = |H_0|_dB + |H_1|_dB + ... + |H_9|_dB

Neighbouring bells overlap, so the total at a band centre is not exactly the
slider value ("band interaction"). The ``correction`` parameter will
compensate for that (prompt 2); for now it has no effect.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import sosfilt, sosfreqz

from dsp.common import FS, N_CHANNELS, ParamSmoother, ParamSpec, Processor, lin_to_db

# Octave-spaced centre frequencies: 31.25 * 2^k Hz, k = 0..9 -> 31.25 ... 16000 Hz.
BAND_FREQS = 31.25 * 2.0 ** np.arange(10)
N_BANDS = len(BAND_FREQS)
BAND_LABELS = ["31 Hz", "63 Hz", "125 Hz", "250 Hz", "500 Hz",
               "1 kHz", "2 kHz", "4 kHz", "8 kHz", "16 kHz"]


def peaking_sos(freqs, gains_db, q: float, fs: int = FS) -> np.ndarray:
    """Second-order sections of peaking filters (RBJ Audio EQ Cookbook).

    For every band with centre f0, gain G (dB) and quality factor Q:

        A     = 10^(G/40)                (square root of the linear peak gain)
        w0    = 2*pi*f0/fs               (centre frequency in rad/sample)
        alpha = sin(w0) / (2*Q)          (sets the bandwidth)

                b0 + b1 z^-1 + b2 z^-2      b0 = 1 + alpha*A    a0 = 1 + alpha/A
        H(z) = ------------------------     b1 = -2 cos(w0)     a1 = -2 cos(w0)
                a0 + a1 z^-1 + a2 z^-2      b2 = 1 - alpha*A    a2 = 1 - alpha/A

    Properties:
      * at the centre, |H(e^{j w0})| = A^2 = 10^(G/20), i.e. exactly G dB;
      * far from the centre (DC and Nyquist), |H| = 1, i.e. 0 dB;
      * G = 0  ->  A = 1  ->  numerator == denominator  ->  H(z) = 1 exactly;
      * G and -G give mirror-image curves (a cut exactly undoes a boost).

    Returns an array of shape (n_bands, 6) with rows [b0, b1, b2, 1, a1, a2]
    (normalised by a0), the format of ``scipy.signal.sosfilt``.
    """
    f0, gain = np.broadcast_arrays(np.atleast_1d(np.asarray(freqs, dtype=np.float64)),
                                   np.atleast_1d(np.asarray(gains_db, dtype=np.float64)))
    A = 10.0 ** (gain / 40.0)
    w0 = 2.0 * np.pi * f0 / fs
    alpha = np.sin(w0) / (2.0 * q)
    cos_w0 = np.cos(w0)

    a0 = 1.0 + alpha / A
    sos = np.column_stack([
        1.0 + alpha * A, -2.0 * cos_w0, 1.0 - alpha * A,   # b0, b1, b2
        a0, -2.0 * cos_w0, 1.0 - alpha / A,                # a0, a1, a2
    ])
    return sos / a0[:, np.newaxis]


def section_responses_db(sos: np.ndarray, freqs, fs: int = FS) -> np.ndarray:
    """Magnitude (dB) of every section on its own: shape (n_sections, len(freqs)).

    Summing the rows gives the cascade response (dB values add up).
    """
    freqs = np.atleast_1d(np.asarray(freqs, dtype=np.float64))
    rows = [sosfreqz(section[np.newaxis, :], worN=freqs, fs=fs)[1] for section in sos]
    return lin_to_db(np.array(rows))


class GraphicEQ(Processor):
    """10-band graphic equalizer, cascade of peaking biquads, state kept per channel."""

    name = "eq"

    @classmethod
    def param_specs(cls) -> list[ParamSpec]:
        specs = [ParamSpec(f"band_{i}_gain_db", -12.0, 12.0, 0.0, "dB", BAND_LABELS[i])
                 for i in range(N_BANDS)]
        specs.append(ParamSpec("q", 0.5, 4.0, 1.41, "", "Q"))
        specs.append(ParamSpec("correction", 0.0, 1.0, 1.0, "", "Band correction"))
        return specs

    def __init__(self, fs: int = FS, n_channels: int = N_CHANNELS):
        super().__init__(fs, n_channels)
        # One smoother per band gain (in dB) and one for Q. Slider moves glide
        # over ~20 ms, so the coefficients change in small steps (no clicks).
        self._gain_smoothers = [ParamSmoother(0.0, fs) for _ in range(N_BANDS)]
        self._q_smoother = ParamSmoother(self._params["q"], fs)
        self._sos = np.zeros((N_BANDS, 6))
        self._zi = np.zeros((N_BANDS, 2, n_channels))
        self.reset()

    # ------------------------------------------------------------ parameters
    def user_gains_db(self) -> np.ndarray:
        """The 10 slider values (the target response at the band centres)."""
        return np.array([self._params[f"band_{i}_gain_db"] for i in range(N_BANDS)])

    def filter_gains_db(self) -> np.ndarray:
        """Gains given to the 10 biquads.

        Without correction these are the slider values. Band interaction
        correction (prompt 2) will replace them by corrected gains here.
        """
        return self.user_gains_db()

    def on_param_change(self, name: str, value: float) -> None:
        """GUI thread: only move smoother targets; the audio thread does the rest."""
        if name == "q":
            self._q_smoother.set_target(value)
        else:  # a band gain or the correction switch
            for smoother, gain in zip(self._gain_smoothers, self.filter_gains_db()):
                smoother.set_target(gain)

    def reset(self) -> None:
        """Clear the filter memories; smoothers sit on the current settings."""
        for smoother, gain in zip(self._gain_smoothers, self.filter_gains_db()):
            smoother.reset(gain)
        self._q_smoother.reset(self._params["q"])
        self._sos = peaking_sos(BAND_FREQS, self.filter_gains_db(), self._params["q"], self.fs)
        # sosfilt state: 2 delay elements per section and per channel.
        self._zi = np.zeros((N_BANDS, 2, self.n_channels))

    # ----------------------------------------------------------- audio thread
    def _settled(self) -> bool:
        return self._q_smoother.settled and all(s.settled for s in self._gain_smoothers)

    def _update_coefficients(self, n: int) -> None:
        """Advance the smoothers by n samples and redesign the biquads.

        The coefficients are updated once, at the start of the block, using
        the smoothed values reached at the end of the block. The filter state
        ``zi`` is kept: resetting it would cause a click.
        """
        gains = np.array([s.next_block(n)[-1] for s in self._gain_smoothers])
        q = self._q_smoother.next_block(n)[-1]
        self._sos = peaking_sos(BAND_FREQS, gains, q, self.fs)

    def _process(self, x: np.ndarray) -> np.ndarray:
        if not self._settled():
            self._update_coefficients(x.shape[0])
        # All 10 sections and both channels in one vectorised call; zi carries
        # the filter memory from this block to the next one.
        y, self._zi = sosfilt(self._sos, x, axis=0, zi=self._zi)
        return y

    # ------------------------------------------------------- analysis / GUI
    def frequency_response(self, freqs) -> np.ndarray:
        """Total magnitude response in dB at ``freqs`` (Hz) for the current settings.

        Uses the target settings (not a glide in progress), so the GUI curve
        follows the sliders immediately.
        """
        freqs = np.atleast_1d(np.asarray(freqs, dtype=np.float64))
        sos = peaking_sos(BAND_FREQS, self.filter_gains_db(), self._params["q"], self.fs)
        _, h = sosfreqz(sos, worN=freqs, fs=self.fs)
        return lin_to_db(h)
