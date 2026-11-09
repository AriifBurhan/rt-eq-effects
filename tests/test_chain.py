"""Tests for ProcessingChain (README section 7).

They only use the modules that exist so far, so they get stronger by
themselves as new modules join the chain.
"""
from __future__ import annotations

import numpy as np
import pytest

from dsp.chain import DEFAULT_BYPASS, ProcessingChain, find_processor_class, load_presets
from tests.signals import stereo, white_noise


def test_modules_follow_order():
    chain = ProcessingChain()
    assert list(chain.modules) == [m for m in chain.ORDER if m in chain.modules]
    assert set(chain.modules) | set(chain.missing) == set(chain.ORDER)


def test_missing_module_is_skipped():
    assert find_processor_class("dsp.does_not_exist", "Foo") is None
    assert find_processor_class("dsp.chain", "NoSuchClass") is None


def test_broken_module_is_not_hidden(tmp_path, monkeypatch):
    """A module that exists but fails to import must raise, not be skipped."""
    (tmp_path / "broken_module_xyz.py").write_text("import package_that_is_not_installed\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(ModuleNotFoundError):
        find_processor_class("broken_module_xyz", "Foo")


def test_default_chain_does_not_change_the_sound():
    """Effects bypassed, EQ flat, signal below the limiter ceiling -> output == input."""
    chain = ProcessingChain()
    x = stereo(white_noise(0.5, amp=0.5))
    y = np.concatenate([chain.process(x[i:i + 512]) for i in range(0, len(x), 512)])
    assert y.dtype == np.float32
    np.testing.assert_allclose(y, x, atol=1e-6)


def test_set_and_get_every_param():
    chain = ProcessingChain()
    for module, specs in chain.param_specs().items():
        for spec in specs:
            path = f"{module}.{spec.name}"
            chain.set_param(path, spec.maximum)
            assert chain.get_param(path) == pytest.approx(spec.maximum)
        chain.set_param(f"{module}.bypass", 1)
        assert chain.get_param(f"{module}.bypass") == 1.0


def test_bad_paths_raise_key_error():
    chain = ProcessingChain()
    with pytest.raises(KeyError):
        chain.set_param("no_dot_here", 1.0)
    with pytest.raises(KeyError):
        chain.set_param("nonexistent_module.mix", 1.0)


def test_load_preset_resets_to_defaults_first():
    chain = ProcessingChain()
    for module, specs in chain.param_specs().items():
        for spec in specs:
            chain.set_param(f"{module}.{spec.name}", spec.maximum)
        chain.set_param(f"{module}.bypass", 1 - DEFAULT_BYPASS[module])

    chain.load_preset({})
    for module, specs in chain.param_specs().items():
        assert chain.get_param(f"{module}.bypass") == float(DEFAULT_BYPASS[module])
        for spec in specs:
            assert chain.get_param(f"{module}.{spec.name}") == pytest.approx(spec.default)


def test_all_presets_load():
    """Every preset can be loaded; keys of missing modules are reported, not fatal."""
    chain = ProcessingChain()
    for name, values in load_presets().items():
        skipped = chain.load_preset(values)
        for path in skipped:
            assert path.split(".")[0] in chain.missing, f"{name}: {path}"
