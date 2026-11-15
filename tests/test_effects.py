"""Effect-specific tests (the general contract is in test_contract.py)."""
from __future__ import annotations

import numpy as np
import pytest

from dsp.common import FS, db_to_lin
from dsp.effects.distortion import Distortion
from dsp.effects.echo import Echo
from dsp.effects.modulation import Chorus, Flanger
from dsp.effects.reverb import SchroederReverb, measure_rt60
from tests.signals import impulse, sine, stereo, white_noise


def make(cls, **params):
    proc = cls()
    for name, value in params.items():
        proc.set_param(name, value)
    proc.reset()
    return proc


def process_in_blocks(proc, x: np.ndarray, block: int = 512) -> np.ndarray:
    return np.concatenate([proc.process(x[i:i + block]) for i in range(0, len(x), block)])


# ------------------------------------------------------------------- echo

# Delays that are a whole number of samples (1 ms = 44.1 samples would be a
# fractional delay, which spreads the impulse over two samples).
@pytest.mark.parametrize("d", [45, 441, 4410, 15435, 88200])
def test_echo_impulse_response(d):
    """Repeats at k*D with amplitudes 1, mix, mix*fb, mix*fb^2, ..."""
    mix, fb = 0.5, 0.6
    echo = make(Echo, delay_ms=d * 1000 / FS, feedback=fb, mix=mix)
    h = process_in_blocks(echo, stereo(impulse(4 * d + 10)))[:, 0]
    assert h[0] == pytest.approx(1.0)
    for k in (1, 2, 3):
        assert h[k * d] == pytest.approx(mix * fb ** (k - 1), abs=1e-6)
    peaks = np.zeros_like(h)
    peaks[[0, d, 2 * d, 3 * d, 4 * d]] = h[[0, d, 2 * d, 3 * d, 4 * d]]
    np.testing.assert_allclose(h, peaks, atol=1e-6)        # nothing between the repeats


def test_echo_delay_change_has_no_click():
    """Moving the delay slider while playing glides: no jump between samples."""
    echo = make(Echo, delay_ms=300.0, mix=1.0, feedback=0.0)
    x = stereo(sine(220.0, 2.0, amp=0.5))
    first = process_in_blocks(echo, x[:FS])
    echo.set_param("delay_ms", 800.0)
    y = np.concatenate([first, process_in_blocks(echo, x[FS:])])[:, 0]
    # During the glide the echo's pitch bends (Doppler), so the steps grow a
    # little (measured 0.05). Jumping the delay instead gives a step of ~0.46.
    assert np.max(np.abs(np.diff(y[FS - 100:]))) < 0.1


# --------------------------------------------------------- chorus / flanger

@pytest.mark.parametrize("cls", [Chorus, Flanger])
def test_mix_zero_is_dry(cls):
    proc = make(cls, mix=0.0)
    x = stereo(white_noise(0.3))
    np.testing.assert_allclose(process_in_blocks(proc, x), x, atol=1e-6)


def test_chorus_delay_follows_lfo():
    """With mix = 1 the chorus output is the input delayed by D(n) between
    delay and delay + depth: an impulse comes out inside that window."""
    chorus = make(Chorus, mix=1.0, delay_ms=20.0, depth_ms=5.0)
    h = process_in_blocks(chorus, stereo(impulse(FS // 10)))
    for ch in range(2):
        arrival = np.flatnonzero(np.abs(h[:, ch]) > 1e-3)
        assert 20.0 <= arrival.min() * 1000 / FS and arrival.max() * 1000 / FS <= 25.0 + 0.1


def test_flanger_makes_comb_notches():
    """Dry + delayed copy cancels some frequencies: the noise spectrum gets deep notches."""
    flanger = make(Flanger, rate_hz=0.05, depth_ms=0.1, delay_ms=2.0, feedback=0.0, mix=0.5)
    x = stereo(white_noise(1.0, amp=0.3))
    y = process_in_blocks(flanger, x)[FS // 2:, 0]
    spectrum = np.abs(np.fft.rfft(y)) ** 2
    smoothed = np.convolve(spectrum, np.ones(50) / 50, mode="same")[100:-100]
    assert 10 * np.log10(smoothed.max() / smoothed.min()) > 15


def test_lfo_restarts_after_reset():
    flanger = make(Flanger)
    x = stereo(white_noise(0.3))
    first = process_in_blocks(flanger, x)
    flanger.reset()
    np.testing.assert_array_equal(process_in_blocks(flanger, x), first)


# ------------------------------------------------------------------ reverb

@pytest.mark.parametrize("damping", [0.0, 0.3])
@pytest.mark.parametrize("rt60", [0.5, 1.5, 3.0])
def test_reverb_rt60(rt60, damping):
    """RT60 measured from the impulse response (Schroeder integration) is within 25 %."""
    reverb = make(SchroederReverb, rt60_s=rt60, damping=damping, mix=1.0)
    h = process_in_blocks(reverb, stereo(impulse(int(FS * (1.5 * rt60 + 1.0)))), block=4096)
    for ch in range(2):
        assert measure_rt60(h[:, ch]) == pytest.approx(rt60, rel=0.25)


def test_reverb_channels_are_decorrelated():
    """Different delays in the right channel: the two tails are not identical."""
    reverb = make(SchroederReverb, mix=1.0)
    h = process_in_blocks(reverb, stereo(impulse(FS)))
    corr = np.corrcoef(h[:, 0], h[:, 1])[0, 1]
    assert abs(corr) < 0.5


# -------------------------------------------------------------- distortion

@pytest.mark.parametrize("drive_db", [0.0, 12.0, 40.0])
@pytest.mark.parametrize("level_db", [-24.0, -6.0, 0.0])
@pytest.mark.parametrize("mix", [0.0, 0.5, 1.0])
def test_distortion_never_exceeds_level(drive_db, level_db, mix):
    dist = make(Distortion, drive_db=drive_db, level_db=level_db, mix=mix)
    x = np.column_stack([white_noise(0.5, amp=1.0), sine(100.0, 0.5, amp=1.0)])
    y = process_in_blocks(dist, x)
    assert np.max(np.abs(y)) <= db_to_lin(level_db) + 1e-6


def test_distortion_adds_harmonics():
    """A pure sine comes out with odd harmonics (3f, 5f, ...)."""
    dist = make(Distortion, drive_db=24.0, tone_hz=12000.0, mix=1.0, level_db=0.0)
    f0 = 441.0                                   # 100 periods in 1 s -> exact FFT bins
    y = process_in_blocks(dist, stereo(sine(f0, 1.0, amp=0.5)))[:, 0]
    spectrum = np.abs(np.fft.rfft(y))
    fundamental, third = spectrum[441], spectrum[3 * 441]
    assert third / fundamental > 0.1
