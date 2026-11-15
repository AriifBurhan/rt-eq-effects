"""pytest configuration: the list of processors that must pass the contract tests.

Whoever writes a new Processor class adds it to ``ALL_PROCESSORS`` below
(README section 11). Every test that takes the ``processor_cls`` fixture then
runs once for each class in the list.
"""
from __future__ import annotations

import pytest

from dsp.common import Processor
from dsp.eq import GraphicEQ
from dsp.eq_fir import FIRGraphicEQ
from dsp.effects.distortion import Distortion
from dsp.effects.echo import Echo
from dsp.effects.modulation import Chorus, Flanger
from dsp.effects.reverb import SchroederReverb
from dsp.output import OutputStage

ALL_PROCESSORS: list[type[Processor]] = [
    GraphicEQ,
    FIRGraphicEQ,   # offline only, but it must follow the same contract
    OutputStage,
    Echo,
    Chorus,
    Flanger,
    SchroederReverb,
    Distortion,
]

# Settings used by the contract tests, keyed by class name.
#
# The tests must not pass "for free": a module that is neutral at its default
# settings (e.g. an EQ with every band at 0 dB) would trivially pass the
# block-equivalence test. List non-trivial settings here for such modules.
# Classes that are not listed are tested at their default settings (the
# effects' defaults already change the sound). Bypass is always switched off.
TEST_PARAMS: dict[str, dict[str, float]] = {
    # All bands at 0 dB would be an identity: use a mixed boost/cut setting.
    "GraphicEQ": {"band_0_gain_db": 6.0, "band_2_gain_db": -6.0,
                  "band_5_gain_db": 9.0, "band_7_gain_db": -12.0,
                  "band_9_gain_db": 4.0, "q": 2.0},
    "FIRGraphicEQ": {"band_0_gain_db": 6.0, "band_2_gain_db": -6.0,
                     "band_5_gain_db": 9.0, "band_7_gain_db": -12.0,
                     "band_9_gain_db": 4.0},
    # +12 dB makes the test noise (peak 0.5) hit the limiter.
    "OutputStage": {"gain_db": 12.0},
}


def make_processor(cls: type[Processor], active: bool = True) -> Processor:
    """Create ``cls`` with bypass off and (optionally) its TEST_PARAMS applied.

    ``reset()`` is called at the end, so the parameter smoothers sit exactly
    on the requested values and no glide is in progress.
    """
    proc = cls()
    proc.set_param("bypass", 0)
    if active:
        for name, value in TEST_PARAMS.get(cls.__name__, {}).items():
            proc.set_param(name, value)
    proc.reset()
    return proc


@pytest.fixture(params=ALL_PROCESSORS, ids=lambda cls: cls.__name__)
def processor_cls(request) -> type[Processor]:
    """Parametrised fixture: one test run per class in ALL_PROCESSORS."""
    return request.param
