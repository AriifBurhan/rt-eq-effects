"""AudioEngine tests that need no sound card: the callback is called directly."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from dsp.chain import ProcessingChain, load_presets
from realtime.engine import AudioEngine
from tests.signals import stereo, white_noise

OK = SimpleNamespace(output_underflow=False, input_overflow=False)
UNDERFLOW = SimpleNamespace(output_underflow=True, input_overflow=False)


def make_engine(block: int = 512, loop: bool = True, n_samples: int = 3000) -> AudioEngine:
    chain = ProcessingChain()
    chain.load_preset(load_presets()["Rock"])
    engine = AudioEngine(chain, block_size=block)
    engine._prepare(stereo(white_noise(n_samples / 44100, seed=4)), loop)
    return engine


def run_callbacks(engine: AudioEngine, n_calls: int, status=OK) -> np.ndarray:
    """Call the file callback like PortAudio would and collect what it writes."""
    out = []
    for _ in range(n_calls):
        outdata = np.zeros((engine.block_size, 2), dtype=np.float32)
        engine._file_callback(outdata, engine.block_size, None, status)
        out.append(outdata)
    return np.concatenate(out)


def test_callback_output_equals_offline_processing():
    """The real-time path gives exactly what offline block processing gives."""
    engine = make_engine(n_samples=4 * 512)
    y_rt = run_callbacks(engine, 4)

    chain = ProcessingChain()
    chain.load_preset(load_presets()["Rock"])
    chain.reset()                      # the engine also resets before playing
    x = engine._audio
    y_off = np.concatenate([chain.process(x[i:i + 512]) for i in range(0, len(x), 512)])
    np.testing.assert_array_equal(y_rt, y_off)


def test_loop_wraps_around_the_file():
    """3000 samples, blocks of 512: the 6th block contains the end and the start."""
    engine = make_engine(block=512, n_samples=3000)
    engine.chain.set_param("eq.bypass", 1)
    engine.chain.set_param("output.bypass", 1)        # identity chain: output == input
    y = run_callbacks(engine, 7)
    idx = np.arange(7 * 512) % 3000
    np.testing.assert_array_equal(y, engine._audio[idx])


def test_last_output_block_is_kept_for_the_gui():
    engine = make_engine()
    y = run_callbacks(engine, 2)
    np.testing.assert_array_equal(engine.last_output_block, y[-512:])


def test_underruns_and_rtf_are_counted():
    engine = make_engine()
    run_callbacks(engine, 3)
    run_callbacks(engine, 2, status=UNDERFLOW)
    stats = engine.stats()
    assert stats["underruns"] == 2
    assert stats["blocks"] == 5
    assert 0.0 < stats["rtf"] < 1.0
    assert len(engine.recent_rtf(3)) == 3
