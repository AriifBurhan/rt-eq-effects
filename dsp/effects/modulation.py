"""Chorus and Flanger: delay lines whose delay is moved by an LFO.

Both read the input back with a time-varying delay

    D[n] = delay + depth * (1 + sin(phi[n])) / 2       (between delay and delay+depth)
    phi[n] = phi[n-1] + 2*pi * rate / fs               (LFO phase, counted per sample)

and mix the delayed copy with the dry signal: y = (1 - mix) * x + mix * wet.
Because D[n] is not an integer, the delayed sample is interpolated linearly
between its two neighbours (fractional delay).

* Chorus: 10-40 ms delay, no feedback. The copy is slightly late and its pitch
  wobbles (the moving delay is a small Doppler shift), so it sounds like a
  second player: a "thicker" sound.
* Flanger: very short delay (0.5-10 ms) with feedback. Adding a signal to a
  copy delayed by D cancels frequencies f = (k + 1/2) / D: a comb filter
  with notches. The LFO sweeps the notches up and down ("jet" sound);
  feedback makes the notches and peaks sharper.

The LFO phase is advanced sample by sample from 0 after reset() (no clock,
no randomness), so the result does not depend on the block size. The right
channel's LFO is shifted by 90 degrees for a wider stereo image.
"""
from __future__ import annotations

import numpy as np

from dsp.common import FS, N_CHANNELS, ParamSmoother, ParamSpec, Processor
from dsp.effects.delayline import DelayLine, feedback_delay

STEREO_PHASE = np.pi / 2


class _ModulatedDelay(Processor):
    """Shared code: LFO, smoothed parameters and the delay line."""

    MAX_DELAY_MS = 50.0
    HAS_FEEDBACK = False

    def __init__(self, fs: int = FS, n_channels: int = N_CHANNELS):
        super().__init__(fs, n_channels)
        self._line = DelayLine(int(self.MAX_DELAY_MS * fs / 1000) + 2, n_channels)
        self._smoothers = {s.name: ParamSmoother(s.default, fs) for s in self.param_specs()}
        # LFO phase offset per channel: 0 for left, 90 degrees for right, ...
        self._channel_phase = STEREO_PHASE * np.arange(n_channels)[np.newaxis, :]
        self._phase = 0.0
        self.reset()

    def on_param_change(self, name: str, value: float) -> None:
        self._smoothers[name].set_target(value)

    def reset(self) -> None:
        self._line.reset()
        self._phase = 0.0
        for name, smoother in self._smoothers.items():
            smoother.reset(self._params[name])

    def _lfo(self, rate_hz: np.ndarray) -> np.ndarray:
        """LFO phase for the next N samples (N, 1), advanced from the stored phase."""
        phase = self._phase + np.cumsum(2.0 * np.pi * rate_hz / self.fs)
        self._phase = float(phase[-1] % (2.0 * np.pi))
        return phase[:, np.newaxis]

    def _process(self, x: np.ndarray) -> np.ndarray:
        n = x.shape[0]
        p = {name: s.next_block(n) for name, s in self._smoothers.items()}
        phase = self._lfo(p["rate_hz"]) + self._channel_phase                 # (N, C)
        delay_ms = p["delay_ms"][:, None] + p["depth_ms"][:, None] * 0.5 * (1.0 + np.sin(phase))
        delay = delay_ms * self.fs / 1000.0                                    # samples
        fb = p["feedback"][:, None] if self.HAS_FEEDBACK else np.zeros((n, 1))
        wet = feedback_delay(self._line, x, delay, fb)
        mix = p["mix"][:, None]
        return (1.0 - mix) * x + mix * wet


class Chorus(_ModulatedDelay):
    name = "chorus"

    @classmethod
    def param_specs(cls) -> list[ParamSpec]:
        return [
            ParamSpec("rate_hz", 0.1, 3.0, 0.8, "Hz", "Rate"),
            ParamSpec("depth_ms", 0.5, 10.0, 3.0, "ms", "Depth"),
            ParamSpec("delay_ms", 10.0, 30.0, 20.0, "ms", "Delay"),
            ParamSpec("mix", 0.0, 1.0, 0.5, "", "Mix"),
        ]


class Flanger(_ModulatedDelay):
    name = "flanger"
    HAS_FEEDBACK = True

    @classmethod
    def param_specs(cls) -> list[ParamSpec]:
        return [
            ParamSpec("rate_hz", 0.05, 5.0, 0.25, "Hz", "Rate"),
            ParamSpec("depth_ms", 0.1, 5.0, 2.0, "ms", "Depth"),
            ParamSpec("delay_ms", 0.5, 5.0, 1.0, "ms", "Delay"),
            ParamSpec("feedback", -0.9, 0.9, 0.5, "", "Feedback"),
            ParamSpec("mix", 0.0, 1.0, 0.5, "", "Mix"),
        ]
