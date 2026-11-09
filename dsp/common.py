"""Shared core: constants, parameter specs, smoothing and the Processor base class.
Changing this file requires agreement of both team members."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FS = 44100
BLOCK_SIZE = 512
N_CHANNELS = 2
DTYPE = np.float32


def db_to_lin(db):
    return 10.0 ** (np.asarray(db, dtype=np.float64) / 20.0)


def lin_to_db(x, floor_db: float = -120.0):
    return np.maximum(20.0 * np.log10(np.maximum(np.abs(x), 1e-12)), floor_db)


@dataclass(frozen=True)
class ParamSpec:
    name: str
    minimum: float
    maximum: float
    default: float
    unit: str = ""   # "dB", "ms", "s", "Hz" or ""
    label: str = ""  # text shown in the GUI


class ParamSmoother:
    """One-pole parameter smoothing that gives identical results for any block split."""

    def __init__(self, value: float, fs: int = FS, time_ms: float = 20.0):
        self.coef = float(np.exp(-1.0 / (fs * time_ms / 1000.0)))
        self.current = float(value)
        self.target = float(value)

    def set_target(self, value: float) -> None:
        self.target = float(value)

    def reset(self, value: float) -> None:
        self.current = float(value)
        self.target = float(value)

    def next_block(self, n: int) -> np.ndarray:
        """Return n smoothed values (float64) and advance the state."""
        k = np.arange(1, n + 1, dtype=np.float64)
        ramp = self.target + (self.current - self.target) * self.coef ** k
        self.current = float(ramp[-1])
        return ramp

    @property
    def settled(self) -> bool:
        return abs(self.current - self.target) < 1e-9


class Processor:
    """Base class for every block-based DSP module."""

    name = "processor"

    def __init__(self, fs: int = FS, n_channels: int = N_CHANNELS):
        self.fs = fs
        self.n_channels = n_channels
        self.bypass = False
        self._specs = {s.name: s for s in self.param_specs()}
        self._params = {s.name: float(s.default) for s in self.param_specs()}

    @classmethod
    def param_specs(cls) -> list[ParamSpec]:
        return []

    def set_param(self, name: str, value: float) -> None:
        if name == "bypass":
            self.bypass = bool(value)
            return
        spec = self._specs[name]  # unknown name -> KeyError on purpose
        value = float(np.clip(value, spec.minimum, spec.maximum))
        self._params[name] = value
        self.on_param_change(name, value)

    def get_param(self, name: str) -> float:
        return self._params[name]

    def on_param_change(self, name: str, value: float) -> None:
        """Called from the GUI thread: only update targets / set flags here."""

    def reset(self) -> None:
        """Clear all internal state (filter states, delay lines, LFO phase)."""

    def process(self, x: np.ndarray) -> np.ndarray:
        if self.bypass:
            return x
        y = self._process(x)
        return np.asarray(y, dtype=DTYPE)

    def _process(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError
