"""Contract tests applied to every class in ALL_PROCESSORS (README sections 5 and 11).

If a processor passes these tests it can be dropped into the real-time chain:
right shape and type, no side effects on the input, no NaN/inf, a working
bypass, and the same output whatever block size the sound card uses.
"""
from __future__ import annotations

import numpy as np
import pytest

from dsp.common import DTYPE, FS
from tests.conftest import make_processor
from tests.signals import white_noise

BLOCK_EQ_TOLERANCE = 1e-5
BLOCK_SCHEMES = [64, 512, 1000, "random"]


# ---------------------------------------------------------------- helpers

def contract_signal(n_channels: int, dur: float = 1.0) -> np.ndarray:
    """Test input of shape (N, C): white noise for 60 % of the time, then silence.

    Each channel gets a different noise seed, so a mix-up between channels
    would show. The silent end checks that tails (echo, reverb, filter
    ringing) continue correctly across block boundaries.
    """
    x = np.column_stack([white_noise(dur, seed=ch + 1) for ch in range(n_channels)])
    x[int(0.6 * len(x)):] = 0.0
    return x.astype(DTYPE)


def block_sizes(total: int, scheme) -> list[int]:
    """Split ``total`` samples into block lengths.

    ``scheme`` is a fixed block size, or "random": a few tiny blocks (1, 2, 3, 7
    samples, to check N >= 1 really works) followed by random sizes from a
    fixed seed, so the test is reproducible.
    """
    if scheme == "random":
        rng = np.random.default_rng(1234)
        sizes = [1, 2, 3, 7]
        while sum(sizes) < total:
            sizes.append(int(rng.integers(1, 1500)))
    else:
        sizes = [scheme] * (total // scheme + 1)
    # Trim the list so the sizes add up to exactly ``total``.
    out, used = [], 0
    for n in sizes:
        n = min(n, total - used)
        if n <= 0:
            break
        out.append(n)
        used += n
    return out


def process_in_blocks(proc, x: np.ndarray, sizes: list[int]) -> np.ndarray:
    """Feed ``x`` to ``proc`` block by block and glue the outputs together."""
    out, start = [], 0
    for n in sizes:
        out.append(proc.process(x[start:start + n]))
        start += n
    return np.concatenate(out, axis=0)


# ------------------------------------------------------------------ tests

def test_param_specs_are_valid(processor_cls):
    """Names are unique, min <= default <= max, and 'bypass' is not redefined."""
    specs = processor_cls.param_specs()
    names = [s.name for s in specs]
    assert len(names) == len(set(names)), f"duplicate parameter names: {names}"
    assert "bypass" not in names, "'bypass' is handled by the base class"
    for s in specs:
        assert s.minimum <= s.default <= s.maximum, f"{s.name}: default outside range"
    assert isinstance(processor_cls.name, str) and processor_cls.name != "processor"


@pytest.mark.parametrize("n", [1, 7, 512, 1000])
def test_output_shape_and_dtype(processor_cls, n):
    """Output has the same shape (N, C) as the input and dtype float32."""
    proc = make_processor(processor_cls)
    x = contract_signal(proc.n_channels)[:n]
    y = proc.process(x)
    assert y.shape == (n, proc.n_channels)
    assert y.dtype == np.float32


def test_input_not_modified(processor_cls):
    """process() must treat its input as read-only."""
    proc = make_processor(processor_cls)
    x = contract_signal(proc.n_channels, dur=0.2)
    x_before = x.copy()
    for start in range(0, len(x), 512):
        proc.process(x[start:start + 512])
    np.testing.assert_array_equal(x, x_before)


def test_silence_gives_finite_output(processor_cls):
    """Silent input -> finite output (no NaN or inf from e.g. 0/0 or log(0))."""
    proc = make_processor(processor_cls)
    x = np.zeros((FS // 2, proc.n_channels), dtype=DTYPE)
    y = process_in_blocks(proc, x, block_sizes(len(x), 512))
    assert np.all(np.isfinite(y))


def test_bypass_returns_input(processor_cls):
    """With bypass on, the output is exactly the input."""
    proc = make_processor(processor_cls)
    proc.set_param("bypass", 1)
    x = contract_signal(proc.n_channels, dur=0.1)
    np.testing.assert_array_equal(proc.process(x), x)


def test_processor_is_active(processor_cls):
    """Guard for the block-equivalence test: the test settings change the sound.

    If this fails, the module is neutral at the settings used by the tests, so
    block equivalence would be checked on an identity. Add meaningful values
    for the class to TEST_PARAMS in tests/conftest.py.
    """
    proc = make_processor(processor_cls)
    x = contract_signal(proc.n_channels)
    y = process_in_blocks(proc, x, block_sizes(len(x), 512))
    assert np.max(np.abs(y - x)) > 1e-3


@pytest.mark.parametrize("scheme", BLOCK_SCHEMES, ids=str)
def test_block_equivalence(processor_cls, scheme):
    """Whole signal at once == the same signal in blocks (max error < 1e-5).

    This is what makes a module safe for real time: its internal state
    (filter memories, delay lines, LFO phase, smoothers) carries over from
    one block to the next exactly as if there were no block boundary.
    """
    proc = make_processor(processor_cls)
    x = contract_signal(proc.n_channels)

    proc.reset()
    y_whole = proc.process(x)

    proc.reset()
    y_blocks = process_in_blocks(proc, x, block_sizes(len(x), scheme))

    assert y_blocks.shape == y_whole.shape
    max_err = float(np.max(np.abs(y_blocks.astype(np.float64) - y_whole)))
    assert max_err < BLOCK_EQ_TOLERANCE, f"max difference {max_err:.3g}"


def _run_short(proc) -> np.ndarray:
    """Process 0.25 s of noise in uneven blocks and return the output."""
    x = contract_signal(proc.n_channels, dur=0.25)
    return process_in_blocks(proc, x, block_sizes(len(x), 1000))


def test_params_at_extremes(processor_cls):
    """Every parameter at its min and max (one at a time, then all together) runs
    without errors and gives finite output of the right shape."""
    specs = processor_cls.param_specs()
    settings = [{s.name: getattr(s, end)} for s in specs for end in ("minimum", "maximum")]
    settings.append({s.name: s.minimum for s in specs})
    settings.append({s.name: s.maximum for s in specs})

    for values in settings:
        proc = make_processor(processor_cls, active=False)
        for name, value in values.items():
            proc.set_param(name, value)
        proc.reset()
        y = _run_short(proc)
        assert y.dtype == np.float32
        assert np.all(np.isfinite(y)), f"non-finite output for {values}"
