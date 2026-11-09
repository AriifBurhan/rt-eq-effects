"""OutputStage tests: output gain and the -1 dBFS peak limiter."""
from __future__ import annotations

import numpy as np
import pytest

from dsp.common import FS, db_to_lin
from dsp.output import CEILING_DB, RELEASE_MS, OutputStage
from tests.signals import sine, stereo, white_noise

CEILING = float(db_to_lin(CEILING_DB))


def process_in_blocks(proc, x: np.ndarray, block: int = 512) -> np.ndarray:
    return np.concatenate([proc.process(x[i:i + block]) for i in range(0, len(x), block)])


def make_output(**params: float) -> OutputStage:
    out = OutputStage()
    for name, value in params.items():
        out.set_param(name, value)
    out.reset()
    return out


@pytest.mark.parametrize("gain_db", [0.0, 6.0, 12.0])
def test_limiter_never_exceeds_ceiling(gain_db):
    """Even +12 dB on a full-scale signal stays below -1 dBFS (no look-ahead needed)."""
    out = make_output(gain_db=gain_db)
    x = np.column_stack([white_noise(1.0, seed=1, amp=1.0), sine(100.0, 1.0, amp=1.0)])
    y = process_in_blocks(out, x)
    assert np.max(np.abs(y)) <= CEILING + 1e-6


def test_quiet_signal_passes_unchanged():
    """Below the ceiling the limiter does nothing: output == input (bit for bit)."""
    out = make_output()
    x = stereo(white_noise(0.5, amp=0.8))          # peak 0.8 < 0.891
    np.testing.assert_array_equal(process_in_blocks(out, x), x)


def test_output_gain():
    out = make_output(gain_db=-6.0)
    x = stereo(white_noise(0.2))
    np.testing.assert_allclose(process_in_blocks(out, x), x * db_to_lin(-6.0), atol=1e-6)


def test_limiter_off_does_not_clip():
    """With the limiter off nothing limits the level (no module clips, README section 7)."""
    out = make_output(gain_db=12.0, limiter=0)
    x = stereo(white_noise(0.2, amp=0.5))
    y = process_in_blocks(out, x)
    assert np.max(np.abs(y)) > 1.5


def test_slow_release():
    """After a loud burst the gain comes back to 1 with the release time constant."""
    out = make_output()
    loud = stereo(sine(1000.0, 0.2, amp=1.0))              # 1 dB over the ceiling
    quiet = stereo(sine(1000.0, 1.0, amp=0.5))
    y = process_in_blocks(out, np.concatenate([loud, quiet]))[len(loud):, 0]
    period = FS // 1000 * 5
    level = lambda seg: np.max(np.abs(seg))
    # Right after the burst the quiet part is still turned down ...
    assert level(y[:period]) < 0.5 * 0.95
    # ... and after a few release time constants it is back to full level.
    settled = int(3 * RELEASE_MS / 1000 * FS)
    assert level(y[settled:settled + period]) == pytest.approx(0.5, abs=1e-3)


def test_gain_change_is_smoothed():
    """A jump of the gain slider does not jump the output level within one sample."""
    out = make_output(limiter=0)
    x = np.full((2048, 2), 0.1, dtype=np.float32)
    first = out.process(x[:1024])
    out.set_param("gain_db", 12.0)
    second = out.process(x[1024:])
    assert second[0, 0] < first[-1, 0] * 1.05             # no step
    assert second[-1, 0] > first[-1, 0] * 2.0             # but it does rise
