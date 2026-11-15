"""Produce every figure and table of the report with one command.

    python -m analysis.run_all                                  # no sound card needed
    python -m analysis.run_all --file audio/test.wav --device   # + real latency measurement

Steps:
  1. analysis.eq_accuracy    EQ accuracy, band interaction correction, IIR vs FIR
  2. analysis.effects_ir     impulse responses, spectrograms, RT60, effect timing
  3. analysis.latency        latency and RTF vs block size (--device: on the sound
                             card, ~20 s per block size; otherwise CPU load only)
  4. analysis.offline_check  offline.py on the test tracks, "Flat == input?"

Everything ends up in results/ and results/figures/.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analysis import eq_accuracy, effects_ir, latency, offline_check


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Run every analysis script.")
    p.add_argument("--file", default=None, help="music file for spectrograms / latency")
    p.add_argument("--device", action="store_true", help="measure latency on the sound card")
    p.add_argument("--seconds", type=float, default=20.0, help="seconds per block size (latency)")
    args = p.parse_args(argv)

    steps = [
        ("EQ accuracy", lambda: eq_accuracy.main()),
        ("Effects", lambda: effects_ir.main(["--file", args.file] if args.file else [])),
        ("Latency", lambda: latency.main(
            (["--file", args.file] if args.file else [])
            + ["--seconds", str(args.seconds)] + ([] if args.device else ["--offline"]))),
        ("Offline end-to-end check", lambda: offline_check.main([])),
    ]
    for name, step in steps:
        print(f"\n{'=' * 70}\n{name}\n{'=' * 70}")
        t0 = time.perf_counter()
        step()
        print(f"[{name}: {time.perf_counter() - t0:.1f} s]")
    results = Path(__file__).resolve().parent.parent / "results"
    print(f"\nDone: {len(list((results / 'figures').glob('*.png')))} figures and "
          f"{len(list(results.glob('*.csv')))} tables in {results}")


if __name__ == "__main__":
    main()
