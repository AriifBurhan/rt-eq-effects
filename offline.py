"""Offline processing: audio file -> ProcessingChain (block by block) -> audio file.

The file is cut into blocks exactly like the sound card would deliver them,
so the result is what you would hear in real time.

    python offline.py input.wav output.wav --preset Rock --block 512
    python offline.py in.wav out.wav --param eq.band_5_gain_db=6 --param echo.bypass=0
"""
from __future__ import annotations

import argparse
import sys
import time
from fractions import Fraction

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from dsp.chain import ProcessingChain, load_presets
from dsp.common import BLOCK_SIZE, DTYPE, FS, N_CHANNELS


def warn(msg: str) -> None:
    print(f"warning: {msg}", file=sys.stderr)


def to_fs(x: np.ndarray, fs_in: int) -> np.ndarray:
    """Resample (N, C) audio from fs_in to FS with a polyphase filter."""
    if fs_in == FS:
        return x
    ratio = Fraction(FS, fs_in).limit_denominator(1000)  # 48000 -> 44100 = 147/160
    warn(f"resampling {fs_in} Hz -> {FS} Hz")
    return resample_poly(x, ratio.numerator, ratio.denominator, axis=0).astype(DTYPE)


def to_channels(x: np.ndarray, n_channels: int = N_CHANNELS) -> np.ndarray:
    """Mono -> copy into every channel; more channels than needed -> keep the first."""
    if x.shape[1] == 1:
        return np.repeat(x, n_channels, axis=1)
    if x.shape[1] > n_channels:
        warn(f"file has {x.shape[1]} channels, using the first {n_channels}")
        return x[:, :n_channels]
    return x


def read_audio(path: str) -> np.ndarray:
    """Read a whole file as float32 (N, N_CHANNELS) at FS."""
    x, fs_in = sf.read(path, dtype="float32", always_2d=True)
    return np.ascontiguousarray(to_channels(to_fs(x, fs_in)), dtype=DTYPE)


def process_blocks(chain: ProcessingChain, x: np.ndarray, block: int) -> np.ndarray:
    """Run x through the chain in blocks of ``block`` samples (last one may be shorter)."""
    y = np.empty_like(x)
    for start in range(0, len(x), block):
        y[start:start + block] = chain.process(x[start:start + block])
    return y


def parse_param(text: str) -> tuple[str, float]:
    """'eq.band_3_gain_db=6' -> ('eq.band_3_gain_db', 6.0)."""
    path, sep, value = text.partition("=")
    if not sep:
        raise argparse.ArgumentTypeError(f"expected module.param=value, got {text!r}")
    return path.strip(), float(value)


def configure_chain(chain: ProcessingChain, preset: str,
                    params: list[tuple[str, float]]) -> None:
    """Load a preset, then apply single --param overrides."""
    presets = load_presets()
    if preset not in presets:
        raise SystemExit(f"unknown preset {preset!r}, available: {', '.join(presets)}")
    skipped = chain.load_preset(presets[preset])
    if skipped:
        warn(f"modules not implemented yet, ignored: {', '.join(skipped)}")
    for path, value in params:
        try:
            chain.set_param(path, value)
        except KeyError as err:
            raise SystemExit(f"--param {path}: {err.args[0]}") from None


def write_audio(path: str, y: np.ndarray, subtype: str) -> None:
    """Write the result. Integer formats cannot hold values beyond ±1, so clip them."""
    if subtype != "FLOAT":
        n_over = int(np.count_nonzero(np.abs(y) > 1.0))
        if n_over:
            warn(f"{n_over} samples above 0 dBFS were clipped when writing {subtype}")
            y = np.clip(y, -1.0, 1.0)
    sf.write(path, y, FS, subtype=subtype)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Process an audio file through the effects chain.")
    p.add_argument("input", help="input audio file (wav, flac, ...)")
    p.add_argument("output", help="output audio file")
    p.add_argument("--preset", default="Flat", help="preset name (default: Flat)")
    p.add_argument("--block", type=int, default=BLOCK_SIZE, help="block size in samples")
    p.add_argument("--param", type=parse_param, action="append", default=[],
                   metavar="MODULE.PARAM=VALUE", help="override one parameter (repeatable)")
    p.add_argument("--tail", type=float, default=0.0,
                   help="seconds of silence appended so echo/reverb tails are not cut")
    p.add_argument("--subtype", default="PCM_16", choices=["PCM_16", "PCM_24", "FLOAT"],
                   help="output sample format (default: PCM_16)")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.block < 1:
        raise SystemExit("--block must be >= 1")

    chain = ProcessingChain()
    if chain.missing:
        warn(f"not implemented yet, skipped: {', '.join(chain.missing)}")
    configure_chain(chain, args.preset, args.param)
    chain.reset()  # smoothers start on the preset values: no glide at the file start

    x = read_audio(args.input)
    if len(x) == 0:
        raise SystemExit(f"{args.input} contains no samples")
    if args.tail > 0:
        x = np.concatenate([x, np.zeros((int(args.tail * FS), x.shape[1]), DTYPE)])

    t0 = time.perf_counter()
    y = process_blocks(chain, x, args.block)
    elapsed = time.perf_counter() - t0
    write_audio(args.output, y, args.subtype)

    dur = len(x) / FS
    n_blocks = -(-len(x) // args.block)  # ceiling division
    print(f"{args.input} -> {args.output}: preset {args.preset!r}, {dur:.1f} s, "
          f"{n_blocks} blocks of {args.block}, processing {elapsed:.2f} s "
          f"(offline RTF {elapsed / dur:.3f})")


if __name__ == "__main__":
    main()
