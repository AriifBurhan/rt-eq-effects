"""Circular-buffer delay line shared by the delay-based effects.

A delay line remembers the last few seconds of a signal. Writing appends
samples at the "write head"; reading looks back D samples:

    read(D)[n] = s[n - D]

The buffer is circular: its length is a power of two and indices wrap with
``index & mask``, so nothing is ever shifted or copied.

Fractional delays (needed when D is modulated by an LFO) use linear
interpolation between the two neighbouring samples:

    s[n - D] ~= (1 - f) * s[i] + f * s[i + 1],   i = floor(n - D),  f = (n - D) - i

Feedback without a per-sample Python loop
-----------------------------------------
For a feedback delay the value written at time n depends on the value read
at n - D. If every read position of a chunk lies *before* the chunk, the
whole chunk can be computed with numpy at once. That is true for chunks of
at most floor(D_min) - 1 samples, so a block is processed in a few such
chunks (one chunk when the delay is longer than the block).
"""
from __future__ import annotations

import numpy as np


class DelayLine:
    """Multi-channel circular buffer with integer and fractional reads."""

    def __init__(self, max_delay: int, n_channels: int):
        size = 1
        while size < max_delay + 4:
            size *= 2
        self.size = size
        self.mask = size - 1
        self.n_channels = n_channels
        self._cols = np.arange(n_channels)[np.newaxis, :]
        self.buf = np.zeros((size, n_channels))
        self.pos = 0  # absolute index of the next sample to be written

    def reset(self) -> None:
        self.buf[:] = 0.0
        self.pos = 0

    def write(self, s: np.ndarray) -> None:
        """Append an (L, C) chunk at the write head."""
        idx = (self.pos + np.arange(s.shape[0])) & self.mask
        self.buf[idx] = s
        self.pos += s.shape[0]

    def read(self, delay: np.ndarray) -> np.ndarray:
        """s[p + i - delay[i]] for the L samples about to be written (p = write head).

        ``delay`` (in samples, may be fractional) has shape (L, 1) or (L, C).
        Only samples that are already written may be read, i.e. delay[i] >= i + 2.
        """
        t = (self.pos + np.arange(delay.shape[0]))[:, np.newaxis] - delay
        i0 = np.floor(t)
        frac = t - i0
        i0 = i0.astype(np.int64)
        a = self.buf[i0 & self.mask, self._cols]
        b = self.buf[(i0 + 1) & self.mask, self._cols]
        return a + frac * (b - a)


def chunks(n: int, min_delay: float):
    """Yield (start, stop) chunks of a block so that a delay of at least
    ``min_delay`` samples only reads samples written before the chunk."""
    step = max(1, int(np.floor(min_delay)) - 1)
    for start in range(0, n, step):
        yield start, min(n, start + step)


def feedback_delay(line: DelayLine, x: np.ndarray, delay: np.ndarray,
                   feedback: np.ndarray) -> np.ndarray:
    """Feedback delay line, computed chunk by chunk:

        d[n] = s[n - D[n]]                 (delayed signal, the "echo")
        s[n] = x[n] + feedback[n] * d[n]   (what goes into the line)

    x: (N, C) input; delay: (N, 1) or (N, C) samples; feedback: (N, 1).
    Returns d with shape (N, C).
    """
    d = np.empty(x.shape)
    for a, b in chunks(x.shape[0], float(delay.min())):
        d[a:b] = line.read(delay[a:b])
        line.write(x[a:b] + feedback[a:b] * d[a:b])
    return d
