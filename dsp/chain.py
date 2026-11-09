"""ProcessingChain: runs every module in a fixed order (README section 7).

    input -> eq -> distortion -> chorus -> flanger -> echo -> reverb -> output

Modules that are not written yet are skipped. As soon as e.g.
``dsp/effects/echo.py`` with class ``Echo`` exists, it joins the chain
automatically, without changing this file.
"""
from __future__ import annotations

import importlib
import json
from pathlib import Path

import numpy as np

from dsp.common import DTYPE, FS, N_CHANNELS, ParamSpec, Processor

# Chain name -> (module path, class name). The chain name is the part before
# the dot in a parameter path such as "echo.mix".
MODULE_CLASSES: dict[str, tuple[str, str]] = {
    "eq": ("dsp.eq", "GraphicEQ"),
    "distortion": ("dsp.effects.distortion", "Distortion"),
    "chorus": ("dsp.effects.modulation", "Chorus"),
    "flanger": ("dsp.effects.modulation", "Flanger"),
    "echo": ("dsp.effects.echo", "Echo"),
    "reverb": ("dsp.effects.reverb", "SchroederReverb"),
    "output": ("dsp.output", "OutputStage"),
}

# Default state: effects are bypassed, EQ (all bands 0 dB) and output are on,
# so the default chain does not change the sound.
DEFAULT_BYPASS: dict[str, bool] = {
    "eq": False,
    "distortion": True,
    "chorus": True,
    "flanger": True,
    "echo": True,
    "reverb": True,
    "output": False,
}

PRESETS_PATH = Path(__file__).resolve().parent.parent / "presets" / "presets.json"

# Copy of README section 10, used only while presets/presets.json does not exist.
FALLBACK_PRESETS: dict[str, dict[str, float]] = {
    "Flat": {},
    "Rock": {"eq.band_1_gain_db": 4, "eq.band_2_gain_db": 3,
             "eq.band_7_gain_db": 3, "eq.band_8_gain_db": 4},
    "Vocal": {"eq.band_4_gain_db": 2, "eq.band_5_gain_db": 4,
              "eq.band_6_gain_db": 3, "eq.band_1_gain_db": -3},
    "Concert Hall": {"reverb.bypass": 0, "reverb.rt60_s": 2.5, "reverb.mix": 0.3},
}


def find_processor_class(module_path: str, class_name: str) -> type[Processor] | None:
    """Import ``module_path.class_name``; return None if it does not exist yet.

    Only a *missing* module or class is skipped. If the module exists but has
    an error inside (for example it imports a package that is not installed),
    the error is raised so it is not silently hidden.
    """
    try:
        module = importlib.import_module(module_path)
    except ModuleNotFoundError as err:
        missing = err.name or ""
        if module_path == missing or module_path.startswith(missing + "."):
            return None
        raise
    return getattr(module, class_name, None)


def load_presets(path: Path | str = PRESETS_PATH) -> dict[str, dict[str, float]]:
    """Read the presets file, or fall back to the README presets if it is missing."""
    path = Path(path)
    if not path.exists():
        return dict(FALLBACK_PRESETS)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def split_path(path: str) -> tuple[str, str]:
    """Split "echo.mix" into ("echo", "mix")."""
    module, sep, param = path.partition(".")
    if not sep or not module or not param:
        raise KeyError(f"parameter path must look like 'module.param', got {path!r}")
    return module, param


class ProcessingChain:
    """All processors in README order, addressed by "module.param" paths."""

    ORDER = ["eq", "distortion", "chorus", "flanger", "echo", "reverb", "output"]

    def __init__(self, fs: int = FS, n_channels: int = N_CHANNELS):
        self.fs = fs
        self.n_channels = n_channels
        self.modules: dict[str, Processor] = {}
        self.missing: list[str] = []
        for name in self.ORDER:
            cls = find_processor_class(*MODULE_CLASSES[name])
            if cls is None:
                self.missing.append(name)
            else:
                self.modules[name] = cls(fs, n_channels)
        self._set_default_bypass()

    def _set_default_bypass(self) -> None:
        for name, module in self.modules.items():
            module.bypass = DEFAULT_BYPASS[name]

    # ------------------------------------------------------------ audio thread
    def process(self, x: np.ndarray) -> np.ndarray:
        """Run one (N, C) block through every module in ORDER."""
        y = np.asarray(x, dtype=DTYPE)
        for module in self.modules.values():
            y = module.process(y)
        return y

    # -------------------------------------------------------------- GUI thread
    def _module(self, name: str) -> Processor:
        if name not in self.modules:
            raise KeyError(f"module {name!r} is not in the chain "
                           f"(available: {list(self.modules)})")
        return self.modules[name]

    def set_param(self, path: str, value: float) -> None:
        """chain.set_param("eq.band_3_gain_db", 6.0), chain.set_param("echo.bypass", 0)."""
        module, param = split_path(path)
        self._module(module).set_param(param, value)

    def get_param(self, path: str) -> float:
        module, param = split_path(path)
        proc = self._module(module)
        if param == "bypass":
            return float(proc.bypass)
        return proc.get_param(param)

    def param_specs(self) -> dict[str, list[ParamSpec]]:
        """{"eq": [ParamSpec, ...], "echo": [...], ...} for the GUI sliders."""
        return {name: module.param_specs() for name, module in self.modules.items()}

    def reset_params(self) -> None:
        """Every parameter back to its default value, bypass back to the default state."""
        for module in self.modules.values():
            for spec in module.param_specs():
                module.set_param(spec.name, spec.default)
        self._set_default_bypass()

    def load_preset(self, values: dict[str, float]) -> list[str]:
        """Reset all parameters to defaults, then apply ``values``.

        Keys of modules that are not in the chain yet are skipped and returned,
        so the caller can report them. A wrong parameter name of an existing
        module still raises KeyError (it is a typo, not a missing module).
        """
        self.reset_params()
        skipped = []
        for path, value in values.items():
            module, _ = split_path(path)
            if module not in self.modules:
                skipped.append(path)
                continue
            self.set_param(path, value)
        return skipped

    def reset(self) -> None:
        """Clear the internal state of every module (filters, delay lines, LFOs)."""
        for module in self.modules.values():
            module.reset()
