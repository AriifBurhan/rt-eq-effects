"""10-band octave graphic equalizer: a cascade of RBJ peaking biquads.

Each band is one second-order IIR section ("biquad") that boosts or cuts a
bell-shaped region around its centre frequency and leaves the rest of the
spectrum at 0 dB. The 10 sections are run one after another (cascade), so the
total response is the product of the band responses, i.e. their *sum in dB*:

    H(z) = H_0(z) * H_1(z) * ... * H_9(z)
    |H|_dB = |H_0|_dB + |H_1|_dB + ... + |H_9|_dB

Neighbouring bells overlap, so the total at a band centre is not exactly the
slider value ("band interaction"). With ``correction = 1`` the gains given to
the filters are adjusted so that the total response hits the slider values
at the band centres (see ``correct_gains``).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.signal import sosfilt, sosfreqz

from dsp.common import FS, N_CHANNELS, ParamSmoother, ParamSpec, Processor, lin_to_db

# Octave-spaced centre frequencies: 31.25 * 2^k Hz, k = 0..9 -> 31.25 ... 16000 Hz.
BAND_FREQS = 31.25 * 2.0 ** np.arange(10)
N_BANDS = len(BAND_FREQS)
BAND_LABELS = ["31 Hz", "63 Hz", "125 Hz", "250 Hz", "500 Hz",
               "1 kHz", "2 kHz", "4 kHz", "8 kHz", "16 kHz"]

# Band interaction correction settings (see correct_gains).
PROTOTYPE_GAIN_DB = 12.0     # band gain used to measure the interaction matrix
MAX_FILTER_GAIN_DB = 24.0    # corrected filter gains are kept within ±24 dB
CORRECTION_TOL_DB = 0.01     # stop iterating when every centre is this close
CORRECTION_MAX_ITER = 6


# ------------------------------------------------------------ filter design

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

    Evaluates H(z) of each biquad on the unit circle, z^-1 = e^{-j 2 pi f / fs}.
    Summing the rows gives the cascade response (dB values add up).
    """
    freqs = np.atleast_1d(np.asarray(freqs, dtype=np.float64))
    z1 = np.exp(-2j * np.pi * freqs / fs)[np.newaxis, :]        # z^-1, shape (1, F)
    b0, b1, b2, a0, a1, a2 = (sos[:, k:k + 1] for k in range(6))  # each (n_sections, 1)
    h = (b0 + b1 * z1 + b2 * z1 ** 2) / (a0 + a1 * z1 + a2 * z1 ** 2)
    return lin_to_db(h)


def cascade_response_db(gains_db, q: float, freqs, fs: int = FS) -> np.ndarray:
    """Total response (dB) at ``freqs`` of the 10 peaking filters with ``gains_db``."""
    return section_responses_db(peaking_sos(BAND_FREQS, gains_db, q, fs), freqs, fs).sum(axis=0)


def target_response_db(freqs, gains_db) -> np.ndarray:
    """The ideal EQ curve: slider values joined by straight lines on a log-frequency
    axis, flat below the first and above the last band centre.

    Used as the target for the FIR design and for the error over the whole
    frequency range.
    """
    log_f = np.log2(np.maximum(np.asarray(freqs, dtype=np.float64), 1e-3))
    return np.interp(log_f, np.log2(BAND_FREQS), np.asarray(gains_db, dtype=np.float64))


# ------------------------------------------------ band interaction correction

@lru_cache(maxsize=32)
def interaction_matrix(q: float, fs: int = FS) -> np.ndarray:
    """Interaction matrix B (10 x 10) for a given Q.

    B[m, k] = response (dB) of band k at the centre of band m, per dB of
    band-k gain, measured with a prototype gain of PROTOTYPE_GAIN_DB.
    The diagonal is exactly 1 (a band reaches its own gain at its centre);
    B[m, k] for k = m ± 1 is the "leak" into the neighbouring band.

    Because dB responses add up in the cascade, the response at the band
    centres is approximately
        response = B @ filter_gains
    The approximation is not exact because a bell's shape changes a little
    with its gain, which is why correct_gains iterates.
    """
    sos = peaking_sos(BAND_FREQS, PROTOTYPE_GAIN_DB, q, fs)
    b = section_responses_db(sos, BAND_FREQS, fs).T / PROTOTYPE_GAIN_DB
    b.setflags(write=False)  # cached: nobody may modify it
    return b


@lru_cache(maxsize=32)
def interaction_matrix_inverse(q: float, fs: int = FS) -> np.ndarray:
    b_inv = np.linalg.inv(interaction_matrix(q, fs))
    b_inv.setflags(write=False)
    return b_inv


def correct_gains(target_db, q: float, fs: int = FS) -> np.ndarray:
    """Filter gains whose cascade response equals ``target_db`` at the band centres.

    Method (interaction matrix + iterative refinement):
      1. linear solution:  g = B^-1 @ t
      2. measure the real response r(g) at the 10 centres (exact formula)
      3. correct the remaining error:  g <- g + B^-1 @ (t - r(g))
      4. repeat 2-3 until the error is below CORRECTION_TOL_DB

    Step 3 is a Newton-like iteration with a fixed (approximate) Jacobian B:
    one cheap 10x10 matrix-vector product per step instead of re-solving.
    With the default Q it converges in 2-4 steps.

    Safety: filter gains are clipped to ±MAX_FILTER_GAIN_DB, and the best
    candidate seen (including the uncorrected gains) is returned, so the
    correction never makes the response worse. That matters for very wide
    bands (Q = 0.5), where some targets cannot be reached at all.
    """
    target = np.asarray(target_db, dtype=np.float64)
    if not np.any(target):
        return np.zeros(N_BANDS)  # flat EQ: keep it an exact identity

    def max_error(gains):
        residual = target - cascade_response_db(gains, q, BAND_FREQS, fs)
        return residual, float(np.max(np.abs(residual)))

    b_inv = interaction_matrix_inverse(float(q), fs)
    best_gains, (_, best_err) = target, max_error(target)        # uncorrected
    gains = np.clip(b_inv @ target, -MAX_FILTER_GAIN_DB, MAX_FILTER_GAIN_DB)
    for _ in range(CORRECTION_MAX_ITER):
        residual, err = max_error(gains)
        if err < best_err:
            best_gains, best_err = gains, err
        if err < CORRECTION_TOL_DB:
            break
        gains = np.clip(gains + b_inv @ residual, -MAX_FILTER_GAIN_DB, MAX_FILTER_GAIN_DB)
    return best_gains


# ------------------------------------------------------------- the processor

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
        self._dirty = False
        self.reset()

    # ------------------------------------------------------------ parameters
    def user_gains_db(self) -> np.ndarray:
        """The 10 slider values (the target response at the band centres)."""
        return np.array([self._params[f"band_{i}_gain_db"] for i in range(N_BANDS)])

    def filter_gains_db(self) -> np.ndarray:
        """Gains given to the 10 biquads: corrected if ``correction`` is on."""
        if self._params["correction"] >= 0.5:
            return correct_gains(self.user_gains_db(), self._params["q"], self.fs)
        return self.user_gains_db()

    def on_param_change(self, name: str, value: float) -> None:
        """GUI thread: no computation here, just targets and a flag.

        Any change can alter the corrected gains of *all* bands (and Q changes
        the interaction), so the audio thread recomputes them once, at the
        start of the next block.
        """
        if name == "q":
            self._q_smoother.set_target(value)
        self._dirty = True

    def reset(self) -> None:
        """Clear the filter memories; smoothers sit on the current settings."""
        self._dirty = False
        gains = self.filter_gains_db()
        for smoother, gain in zip(self._gain_smoothers, gains):
            smoother.reset(gain)
        self._q_smoother.reset(self._params["q"])
        self._sos = peaking_sos(BAND_FREQS, gains, self._params["q"], self.fs)
        # sosfilt state: 2 delay elements per section and per channel.
        self._zi = np.zeros((N_BANDS, 2, self.n_channels))

    # ----------------------------------------------------------- audio thread
    def _settled(self) -> bool:
        return self._q_smoother.settled and all(s.settled for s in self._gain_smoothers)

    def _update_targets(self) -> None:
        """A slider moved: compute the (corrected) filter gains once.

        This is the only place the correction runs on the audio thread, and
        only after a change (about 0.1-0.2 ms, see analysis/eq_accuracy.py).
        """
        self._dirty = False  # cleared first: a change during the update sets it again
        for smoother, gain in zip(self._gain_smoothers, self.filter_gains_db()):
            smoother.set_target(gain)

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
        if self._dirty:
            self._update_targets()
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
