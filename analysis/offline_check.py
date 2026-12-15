"""End-to-end check with offline.py: test tracks x presets, and "Flat == input?".

    python -m analysis.offline_check                 # every file in audio/
    python -m analysis.offline_check --tracks a.wav b.wav c.wav

Each track is processed with the presets Flat, Rock and Concert Hall exactly
as ``python offline.py in.wav out.wav --preset P`` would do it. Outputs go to
results/offline/. For "Flat" the output must equal the input sample for sample,
unless the input is louder than the limiter ceiling (-1 dBFS): then only the
limiter may change it. If audio/ is empty, three synthetic tracks are used.

Saves results/offline_check.csv.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import soundfile as sf

import offline
from dsp.common import FS, db_to_lin
from dsp.output import CEILING_DB
from tests.signals import stereo, sweep, white_noise

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
OUT_DIR = RESULTS_DIR / "offline"
PRESETS = ("Flat", "Rock", "Concert Hall")
AUDIO_EXT = {".wav", ".flac", ".mp3", ".ogg", ".aiff", ".aif"}


def synthetic_tracks() -> list[Path]:
    """Three stand-in tracks when audio/ is empty: music-like, sweep, and a loud one."""
    from analysis.effects_ir import synthetic_music
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tracks = {
        "synthetic_music.wav": synthetic_music(6.0),
        "synthetic_sweep_noise.wav": stereo(0.4 * sweep(dur=5.0, amp=1.0) + white_noise(5.0, amp=0.1)),
        "synthetic_loud.wav": stereo(sweep(dur=3.0, amp=1.0)),      # peaks at 0 dBFS
    }
    paths = []
    for name, x in tracks.items():
        path = OUT_DIR / name
        sf.write(path, x, FS, subtype="PCM_16")
        paths.append(path)
    return paths


def check_track(path: Path) -> list[dict]:
    rows = []
    x = offline.read_audio(str(path))                       # what offline.py feeds the chain
    x16 = np.round(np.clip(x, -1, 1) * 32767) / 32767        # roughly what PCM_16 can hold
    peak_db = 20 * np.log10(max(float(np.max(np.abs(x))), 1e-9))
    for preset in PRESETS:
        out = OUT_DIR / f"{path.stem}_{preset.replace(' ', '_')}.wav"
        offline.main([str(path), str(out), "--preset", preset])
        y, fs = sf.read(out, dtype="float32", always_2d=True)
        diff = float(np.max(np.abs(y - x16[:len(y)]))) if len(y) == len(x16) else float("nan")
        rows.append({"track": path.name, "preset": preset, "input_peak_dbfs": peak_db,
                     "output_peak_dbfs": 20 * np.log10(max(float(np.max(np.abs(y))), 1e-9)),
                     "max_diff_to_input": diff,
                     "limiter_active": bool(peak_db > CEILING_DB),
                     "flat_equals_input": (diff <= 1.0 / 32767) if preset == "Flat" else ""})
    return rows


def write_csv(rows: list[dict]) -> Path:
    path = RESULTS_DIR / "offline_check.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
    return path


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="offline.py end-to-end check.")
    p.add_argument("--tracks", nargs="*", help="audio files (default: everything in audio/)")
    args = p.parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    tracks = [Path(t) for t in args.tracks] if args.tracks else sorted(
        f for f in (ROOT / "audio").glob("*") if f.suffix.lower() in AUDIO_EXT)
    if not tracks:
        print("audio/ is empty: using synthetic tracks")
        tracks = synthetic_tracks()

    rows = [row for t in tracks for row in check_track(t)]
    print(f"\n{'track':<28}{'preset':<14}{'in peak':>9}{'out peak':>10}{'max diff':>10}  flat ok")
    for r in rows:
        print(f"{r['track'][:27]:<28}{r['preset']:<14}{r['input_peak_dbfs']:>9.2f}"
              f"{r['output_peak_dbfs']:>10.2f}{r['max_diff_to_input']:>10.5f}  {r['flat_equals_input']}")
    print("saved", write_csv(rows))
    ceiling = float(db_to_lin(CEILING_DB))
    for r in rows:
        if r["preset"] == "Flat" and not r["flat_equals_input"]:
            reason = "limiter (input above -1 dBFS)" if r["limiter_active"] else "UNEXPECTED"
            print(f"note: Flat differs from input for {r['track']}: {reason}; ceiling {ceiling:.3f}")


if __name__ == "__main__":
    main()
