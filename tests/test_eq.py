"""GraphicEQ-specific tests (the general contract is in test_contract.py)."""
from __future__ import annotations

import numpy as np
import pytest

from dsp.common import FS
from dsp.eq import BAND_FREQS, N_BANDS, GraphicEQ, peaking_sos
from tests.signals import impulse, sine, stereo, white_noise


def process_in_blocks(eq: GraphicEQ, x: np.ndarray, block: int = 512) -> np.ndarray:
    return np.concatenate([eq.process(x[i:i + block]) for i in range(0, len(x), block)])


def make_eq(**params: float) -> GraphicEQ:
    eq = GraphicEQ()
    for name, value in params.items():
        eq.set_param(name, value)
    eq.reset()
    return eq


def steady_gain_db(x: np.ndarray, y: np.ndarray, freq: float, skip_s: float = 0.5) -> float:
    """Output/input level ratio (dB) of a sine, after the filter has settled.

    The RMS is taken over a whole number of periods, so a partial period does
    not bias the result.
    """
    start = int(skip_s * FS)
    period = FS / freq
    n = int(np.floor((len(x) - start) / period) * period)
    rms = lambda s: np.sqrt(np.mean(s[start:start + n].astype(np.float64) ** 2))
    return 20.0 * np.log10(rms(y) / rms(x))


@pytest.mark.parametrize("q", [0.5, 1.41, 4.0])
@pytest.mark.parametrize("correction", [0, 1])
def test_all_bands_at_zero_db_is_identity(q, correction):
    """G = 0 dB gives b == a for every biquad, so the output equals the input."""
    eq = make_eq(q=q, correction=correction)
    x = np.column_stack([white_noise(0.5, seed=1), white_noise(0.5, seed=2)])
    y = process_in_blocks(eq, x)
    np.testing.assert_allclose(y, x, rtol=0, atol=1e-7)


@pytest.mark.parametrize("gain_db", [6.0, -6.0])
@pytest.mark.parametrize("band", range(N_BANDS))
def test_single_band_gain_at_centre(band, gain_db):
    """One band at ±6 dB: a sine at that band's centre comes out ±6 dB louder."""
    eq = make_eq(**{f"band_{band}_gain_db": gain_db})
    x = stereo(sine(BAND_FREQS[band], dur=1.5, amp=0.25))
    y = process_in_blocks(eq, x)
    assert steady_gain_db(x[:, 0], y[:, 0], BAND_FREQS[band]) == pytest.approx(gain_db, abs=0.05)


def test_peaking_filter_formula():
    """RBJ peaking filter: exactly G dB at f0 and 0 dB far away from f0."""
    from scipy.signal import sosfreqz
    for f0, g in [(125.0, 12.0), (1000.0, -9.0), (16000.0, 6.0)]:
        sos = peaking_sos(f0, g, q=1.41)
        _, h = sosfreqz(sos, worN=np.array([f0, 0.0, FS / 2]), fs=FS)
        np.testing.assert_allclose(20 * np.log10(np.abs(h)), [g, 0.0, 0.0], atol=1e-9)


def test_frequency_response_matches_processing():
    """frequency_response() predicts what _process() really does.

    The FFT of the impulse response measured through the block-based
    processing must match the analytic response of the cascade.
    """
    gains = {f"band_{i}_gain_db": g for i, g in enumerate([4, 3, -2, 0, -6, 5, 0, 3, 4, -8])}
    eq = make_eq(q=2.0, **gains)
    h = process_in_blocks(eq, stereo(impulse(FS)))[:, 0].astype(np.float64)

    spectrum = np.fft.rfft(h)
    bin_freqs = np.fft.rfftfreq(len(h), 1.0 / FS)
    pick = np.unique(np.geomspace(20, 20000, 200).astype(int))  # 1 Hz bins -> index = Hz
    measured_db = 20 * np.log10(np.abs(spectrum[pick]))
    np.testing.assert_allclose(measured_db, eq.frequency_response(bin_freqs[pick]), atol=0.01)


def test_param_change_glides_to_new_gain():
    """A slider move while playing is smoothed and reaches the new gain."""
    eq = make_eq()
    x = stereo(sine(1000.0, dur=1.0, amp=0.25))
    first = process_in_blocks(eq, x[:FS // 4])
    eq.set_param("band_5_gain_db", 6.0)            # 1 kHz band, mid-stream
    rest = process_in_blocks(eq, x[FS // 4:])
    y = np.concatenate([first, rest])

    assert steady_gain_db(x[:, 0], y[:, 0], 1000.0, skip_s=0.6) == pytest.approx(6.0, abs=0.05)
    # Smoothing: right after the change the gain is still close to 0 dB,
    # it does not jump to +6 dB inside the first block.
    first_block = slice(FS // 4, FS // 4 + 512)
    peak_ratio = np.max(np.abs(y[first_block, 0])) / 0.25
    assert peak_ratio < 10 ** (3.0 / 20)


def test_frequency_response_uses_current_settings():
    eq = make_eq(band_3_gain_db=-12.0)
    assert eq.frequency_response(BAND_FREQS[3])[0] == pytest.approx(-12.0, abs=1e-9)
    eq.set_param("band_3_gain_db", 0.0)
    assert np.max(np.abs(eq.frequency_response(BAND_FREQS))) < 1e-9
