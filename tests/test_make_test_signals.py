"""The generated test sounds: right files, safe levels, pink noise flat per EQ band."""
import numpy as np
import soundfile as sf
from scipy.signal import welch

from analysis.make_test_signals import SIGNALS, pink_noise, write_all
from dsp.common import FS
from dsp.eq import BAND_FREQS


def band_energy_db(x: np.ndarray) -> np.ndarray:
    f, p = welch(x, FS, nperseg=16384)
    return np.array([10 * np.log10(p[(f >= fc / np.sqrt(2)) & (f < fc * np.sqrt(2))].sum())
                     for fc in BAND_FREQS])


def test_pink_noise_has_equal_energy_in_every_band():
    e = band_energy_db(pink_noise(10.0))
    assert np.max(e) - np.min(e) < 1.0


def test_all_files_are_written_below_full_scale(tmp_path):
    paths = write_all(tmp_path)
    assert len(paths) == len(SIGNALS)
    for path in paths:
        x, fs = sf.read(path)
        assert fs == FS and x.shape[1] == 2
        assert np.max(np.abs(x)) < 0.6                 # at most about -5 dBFS
        assert abs(x[0, 0]) < 1e-3 or "clicks" in path.name or "drum" in path.name  # faded in
