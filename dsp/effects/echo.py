"""Echo: feedback delay line on a circular buffer (README section 8).

    d[n] = x[n - D] + feedback * d[n - D]     (each echo is the previous one,
                                                D samples later, times feedback)
    y[n] = x[n] + mix * d[n]

Impulse response: 1 at n = 0, then mix, mix*fb, mix*fb^2, ... at D, 2D, 3D, ...

D = delay_ms * fs / 1000. When the delay slider moves, D glides slowly
(150 ms smoothing) instead of jumping: a jump would read from a completely
different place in the buffer and click; the glide only bends the pitch of
the echoes for a moment, like a tape echo.
"""
from __future__ import annotations

import numpy as np

from dsp.common import FS, N_CHANNELS, ParamSmoother, ParamSpec, Processor
from dsp.effects.delayline import DelayLine, feedback_delay

MAX_DELAY_MS = 2000.0
DELAY_SMOOTH_MS = 150.0


class Echo(Processor):
    name = "echo"

    @classmethod
    def param_specs(cls) -> list[ParamSpec]:
        return [
            ParamSpec("delay_ms", 1.0, MAX_DELAY_MS, 350.0, "ms", "Delay"),
            ParamSpec("feedback", 0.0, 0.9, 0.35, "", "Feedback"),
            ParamSpec("mix", 0.0, 1.0, 0.3, "", "Mix"),
        ]

    def __init__(self, fs: int = FS, n_channels: int = N_CHANNELS):
        super().__init__(fs, n_channels)
        self._line = DelayLine(int(MAX_DELAY_MS * fs / 1000) + 2, n_channels)
        self._delay = ParamSmoother(self._delay_samples(), fs, time_ms=DELAY_SMOOTH_MS)
        self._feedback = ParamSmoother(self._params["feedback"], fs)
        self._mix = ParamSmoother(self._params["mix"], fs)
        self.reset()

    def _delay_samples(self) -> float:
        return self._params["delay_ms"] * self.fs / 1000.0

    def on_param_change(self, name: str, value: float) -> None:
        if name == "delay_ms":
            self._delay.set_target(self._delay_samples())
        elif name == "feedback":
            self._feedback.set_target(value)
        elif name == "mix":
            self._mix.set_target(value)

    def reset(self) -> None:
        self._line.reset()
        self._delay.reset(self._delay_samples())
        self._feedback.reset(self._params["feedback"])
        self._mix.reset(self._params["mix"])

    def _process(self, x: np.ndarray) -> np.ndarray:
        n = x.shape[0]
        delay = self._delay.next_block(n)[:, np.newaxis]
        fb = self._feedback.next_block(n)[:, np.newaxis]
        mix = self._mix.next_block(n)[:, np.newaxis]
        d = feedback_delay(self._line, x, delay, fb)
        return x + mix * d
