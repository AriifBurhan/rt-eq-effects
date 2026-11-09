"""GraphicEQ and FIRGraphicEQ tests (the general contract is in test_contract.py)."""
from __future__ import annotations

import numpy as np
import pytest

import dsp.eq
from dsp.common import FS
from dsp.eq import (BAND_FREQS, MAX_FILTER_GAIN_DB, N_BANDS, GraphicEQ,
                    cascade_response_db, correct_gains, peaking_sos)
from dsp.eq_fir import FIRGraphicEQ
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
    assert eq.frequency_response(BAND_FREQS[3])[0] == pytest.approx(-12.0, abs=0.01)
    eq.set_param("band_3_gain_db", 0.0)
    assert np.max(np.abs(eq.frequency_response(BAND_FREQS))) < 1e-9


# ------------------------------------------------- band interaction correction

CORRECTION_SETTINGS = {
    "single_band": [0, 0, 0, 0, 0, 12, 0, 0, 0, 0],
    "bass_boost": [12, 12, 12, 0, 0, 0, 0, 0, 0, 0],
    "alternating": [12, -12] * 5,
    "rock": [0, 4, 3, 0, 0, 0, 0, 3, 4, 0],
    "random": list(np.round(np.random.default_rng(7).uniform(-12, 12, N_BANDS), 1)),
}


def band_params(gains) -> dict[str, float]:
    return {f"band_{i}_gain_db": float(g) for i, g in enumerate(gains)}


@pytest.mark.parametrize("setting", CORRECTION_SETTINGS)
def test_correction_hits_slider_values_at_band_centres(setting):
    """With correction on (default Q), every band centre is within 0.05 dB of its slider."""
    gains = CORRECTION_SETTINGS[setting]
    eq = make_eq(**band_params(gains))
    np.testing.assert_allclose(eq.frequency_response(BAND_FREQS), gains, atol=0.05)


def test_correction_off_uses_slider_values():
    gains = CORRECTION_SETTINGS["rock"]
    eq = make_eq(correction=0, **band_params(gains))
    np.testing.assert_array_equal(eq.filter_gains_db(), gains)


@pytest.mark.parametrize("q", [0.5, 1.41, 4.0])
@pytest.mark.parametrize("setting", CORRECTION_SETTINGS)
def test_correction_is_never_worse(q, setting):
    """Even when a target is unreachable (very wide bands), the corrected gains
    stay bounded and the error does not grow."""
    target = np.array(CORRECTION_SETTINGS[setting], dtype=float)
    corrected = correct_gains(target, q)
    err = lambda g: np.max(np.abs(cascade_response_db(g, q, BAND_FREQS) - target))
    assert np.all(np.abs(corrected) <= MAX_FILTER_GAIN_DB)
    assert err(corrected) <= err(target) + 1e-9


def test_correction_runs_only_when_a_slider_moves(monkeypatch):
    """The correction is computed once per change, not in every block."""
    calls = []
    original = dsp.eq.correct_gains
    monkeypatch.setattr(dsp.eq, "correct_gains", lambda *a: calls.append(1) or original(*a))
    eq = make_eq(**band_params(CORRECTION_SETTINGS["rock"]))
    calls.clear()
    x = stereo(white_noise(0.2))
    process_in_blocks(eq, x)
    assert calls == []                      # nothing changed -> no correction
    eq.set_param("band_4_gain_db", 5.0)
    eq.set_param("band_5_gain_db", -3.0)    # two moves before the next block
    process_in_blocks(eq, x)
    assert len(calls) == 1                  # computed once, at the next block start


# ------------------------------------------------------------ FIR equalizer

def make_fir(numtaps: int = 1025, **params: float) -> FIRGraphicEQ:
    fir = FIRGraphicEQ(numtaps=numtaps)
    for name, value in params.items():
        fir.set_param(name, value)
    fir.reset()
    return fir


def test_fir_is_linear_phase():
    """Symmetric impulse response h[n] = h[L-1-n] -> constant group delay."""
    fir = make_fir(**band_params(CORRECTION_SETTINGS["rock"]))
    h = process_in_blocks(fir, stereo(impulse(fir.numtaps)))[:, 0]
    np.testing.assert_allclose(h, h[::-1], atol=1e-6)
    assert fir.delay_samples == (fir.numtaps - 1) // 2


def test_flat_fir_is_a_pure_delay():
    """All bands at 0 dB: the output is the input delayed by (L-1)/2 samples."""
    fir = make_fir()
    x = stereo(white_noise(0.3))
    y = process_in_blocks(fir, x)
    d = fir.delay_samples
    np.testing.assert_allclose(y[d:], x[:-d], atol=1e-5)


def test_longer_fir_is_more_accurate():
    """Frequency resolution ~ fs / L: the 4097-tap filter follows the bass bands better."""
    gains = CORRECTION_SETTINGS["rock"]
    errors = [np.max(np.abs(make_fir(n, **band_params(gains)).frequency_response(BAND_FREQS)
                            - gains)) for n in (1025, 4097)]
    assert errors[1] < errors[0]
    assert errors[1] < 0.6


def test_fir_rejects_even_length():
    with pytest.raises(ValueError):
        FIRGraphicEQ(numtaps=1024)
