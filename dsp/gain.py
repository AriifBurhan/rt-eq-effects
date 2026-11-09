"""Temporary example processor that shows the Processor contract.

It will be deleted once GraphicEQ exists (prompt 1). Keep it as a template:
every module follows the same five steps shown here.
"""
from __future__ import annotations

import numpy as np

from dsp.common import FS, N_CHANNELS, ParamSmoother, ParamSpec, Processor, db_to_lin


class Gain(Processor):
    """y[n] = g[n] * x[n], where g[n] glides smoothly to the target gain."""

    name = "gain"

    # 1) Parameters: the GUI builds its sliders from this list.
    @classmethod
    def param_specs(cls) -> list[ParamSpec]:
        return [ParamSpec("gain_db", -24.0, 12.0, 0.0, "dB", "Gain")]

    # 2) Constructor: base class first, then internal state, then reset().
    def __init__(self, fs: int = FS, n_channels: int = N_CHANNELS):
        super().__init__(fs, n_channels)
        # The smoother works on the *linear* gain. A one-pole smoother
        # (time constant 20 ms) turns a slider jump into an exponential glide,
        # so there is no audible click ("zipper noise").
        self._gain = ParamSmoother(self._target_gain(), fs)
        self.reset()

    def _target_gain(self) -> float:
        return float(db_to_lin(self._params["gain_db"]))

    # 3) GUI thread: only move the smoother target, no heavy work.
    def on_param_change(self, name: str, value: float) -> None:
        if name == "gain_db":
            self._gain.set_target(self._target_gain())

    # 4) Reset: clear state, settle the smoother on the current value.
    def reset(self) -> None:
        self._gain.reset(self._target_gain())

    # 5) Audio thread: vectorised, no printing, input is not modified.
    def _process(self, x: np.ndarray) -> np.ndarray:
        g = self._gain.next_block(x.shape[0])  # shape (N,), one gain per sample
        return x * g[:, np.newaxis]            # broadcast over the channels
