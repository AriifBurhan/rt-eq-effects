"""Latency and CPU load vs block size (material for "Real-Time Implementation").

Run from the project root, on the computer with the sound card:

    python -m analysis.latency --file audio/test.wav           # ~20 s per block size
    python -m analysis.latency --file audio/test.wav --seconds 5
    python -m analysis.latency --offline                         # no sound card: CPU load only

For every block size (128, 256, 512, 1024 samples):
  * theoretical latency = block_size / fs      (one block is buffered by us)
  * device latency      = stream.latency        (reported by PortAudio for the
                                                 device buffers, input + output)
  * total latency       = device + theoretical  (README section 9)
  * mean / max RTF      = processing time / block duration
  * underruns           = number of output underflows reported by PortAudio
All modules in the chain are switched on (bypass off) with the "Rock" preset,
so this is the worst case CPU load.

Saves results/latency.csv and results/figures/latency_vs_blocksize.png.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

if __package__ in (None, ""):  # also allow "python analysis/latency.py"
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis.plot_style import COLORS, INK_SECONDARY, apply_style, save_figure
from dsp.chain import ProcessingChain, load_presets
from dsp.common import DTYPE, FS
from offline import read_audio
from realtime.engine import AudioEngine
from tests.signals import stereo, white_noise

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
BLOCK_SIZES = (128, 256, 512, 1024)
WARMUP_S = 1.0       # ignore the stream start-up (first callbacks, initial underflow)
RTF_TARGET = 0.3     # README section 9


def make_chain() -> ProcessingChain:
    """Every available module switched on, EQ on the Rock preset."""
    chain = ProcessingChain()
    chain.load_preset(load_presets()["Rock"])
    for name in chain.modules:
        chain.set_param(f"{name}.bypass", 0)
    return chain


def test_audio(path: str | None) -> np.ndarray:
    """The music file, or 10 s of noise when no file is given."""
    if path:
        return read_audio(path)
    return stereo(white_noise(10.0, seed=5, amp=0.3))


def measure_device(audio: np.ndarray, block: int, seconds: float, latency: str) -> dict:
    """Play ``audio`` through the chain on the sound card and collect statistics."""
    engine = AudioEngine(make_chain(), block_size=block, latency=latency)
    engine.start_array(audio, loop=True)
    time.sleep(WARMUP_S)
    engine.reset_stats()
    time.sleep(seconds)
    stats = engine.stats()
    engine.stop()
    return {"device_latency_ms": stats["device_latency_ms"], "rtf_mean": stats["rtf"],
            "rtf_max": stats["rtf_max"], "underruns": stats["underruns"]}


def measure_offline(audio: np.ndarray, block: int, seconds: float, latency: str = "") -> dict:
    """Same processing without a sound card: CPU load only (no device latency/underruns)."""
    chain = make_chain()
    n_blocks = int(seconds * FS / block)
    times = np.empty(n_blocks)
    for i in range(n_blocks):
        idx = np.arange(i * block, (i + 1) * block)
        x = np.take(audio, idx, axis=0, mode="wrap").astype(DTYPE)
        t0 = time.perf_counter()
        chain.process(x)
        times[i] = time.perf_counter() - t0
    rtf = times * FS / block
    return {"device_latency_ms": float("nan"), "rtf_mean": float(rtf.mean()),
            "rtf_max": float(rtf.max()), "underruns": float("nan")}


def run(audio: np.ndarray, seconds: float, offline: bool, latency: str = "low") -> list[dict]:
    rows = []
    for block in BLOCK_SIZES:
        print(f"block {block:5d}: measuring {seconds:.0f} s ...", flush=True)
        measured = (measure_offline if offline else measure_device)(audio, block, seconds, latency)
        block_ms = 1000.0 * block / FS
        rows.append({"block_size": block, "block_ms": block_ms, **measured,
                     "total_latency_ms": measured["device_latency_ms"] + block_ms,
                     "seconds": seconds, "mode": "offline" if offline else f"device ({latency})"})
        print("   " + ", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}"
                                for k, v in rows[-1].items()))
    return rows


def write_csv(rows: list[dict]) -> Path:
    path = RESULTS_DIR / "latency.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
    return path


def read_csv() -> list[dict]:
    """results/latency.csv back as rows with numbers (e.g. measured on another computer)."""
    with open(RESULTS_DIR / "latency.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [{k: (v if k == "mode" else int(v) if k == "block_size" else float(v)) for k, v in r.items()}
            for r in rows]


def plot(rows: list[dict]) -> Path:
    """Left: latency (stacked: our block + device buffers). Right: mean / max RTF."""
    blocks = [str(r["block_size"]) for r in rows]
    block_ms = np.array([r["block_ms"] for r in rows])
    device_ms = np.nan_to_num([r["device_latency_ms"] for r in rows])
    fig, (ax_lat, ax_rtf) = plt.subplots(1, 2, figsize=(9.0, 4.0))

    bars = ax_lat.bar(blocks, block_ms, color=COLORS[0], label="Block buffer (N / fs)")
    if np.any(device_ms):
        top = ax_lat.bar(blocks, device_ms, bottom=block_ms, color=COLORS[1],
                         label="Device (stream.latency)")
        # Label the stacked bar with the *total* latency, not the top segment.
        ax_lat.bar_label(top, labels=[f"{t:.1f}" for t in block_ms + device_ms], padding=2,
                         fontsize=8, color=INK_SECONDARY)
    else:
        ax_lat.bar_label(bars, fmt="%.1f", padding=2, fontsize=8, color=INK_SECONDARY)
    # Leave room above the bars for the legend (bars can be almost equally high).
    ax_lat.set_ylim(0, 1.45 * float(np.max(block_ms + device_ms)))
    ax_lat.set_xlabel("Block size (samples)")
    ax_lat.set_ylabel("Latency (ms)")
    ax_lat.set_title("Latency")
    ax_lat.grid(axis="x", visible=False)
    ax_lat.legend(loc="upper left")

    x = np.arange(len(rows))
    ax_rtf.plot(x, [r["rtf_mean"] for r in rows], marker="o", color=COLORS[0], label="Mean RTF")
    ax_rtf.plot(x, [r["rtf_max"] for r in rows], marker="o", color=COLORS[1], label="Max RTF")
    ax_rtf.axhline(RTF_TARGET, color=INK_SECONDARY, linestyle="--", linewidth=1.0)
    ax_rtf.text(x[-1], RTF_TARGET, " target 0.3", va="bottom", ha="right", fontsize=8,
                color=INK_SECONDARY)
    ax_rtf.set_xticks(x, blocks)
    ax_rtf.set_ylim(0, max(1.05, 1.1 * max(r["rtf_max"] for r in rows)))
    ax_rtf.axhline(1.0, color=INK_SECONDARY, linewidth=1.0)
    ax_rtf.text(x[-1], 1.0, "RTF = 1 (too slow) ", va="bottom", ha="right", fontsize=8,
                color=INK_SECONDARY)
    ax_rtf.set_xlabel("Block size (samples)")
    ax_rtf.set_ylabel("Real-time factor")
    mode = rows[0]["mode"]
    ax_rtf.set_title("CPU load" + (" (offline, no device)" if mode == "offline" else ""))
    ax_rtf.legend(loc="center right")
    return save_figure(fig, "latency_vs_blocksize")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Latency and RTF vs block size.")
    p.add_argument("--file", default=None, help="music file (default: generated noise)")
    p.add_argument("--seconds", type=float, default=20.0, help="seconds per block size")
    p.add_argument("--offline", action="store_true", help="no sound card: measure CPU load only")
    p.add_argument("--latency", default="low", choices=["low", "high"],
                   help="device buffer size requested from PortAudio (default: low)")
    p.add_argument("--from-csv", action="store_true",
                   help="do not measure: redraw the figure from results/latency.csv")
    args = p.parse_args(argv)
    if args.from_csv:
        apply_style()
        print("saved", plot(read_csv()))
        return

    chain = ProcessingChain()
    print("modules in the chain:", ", ".join(chain.modules),
          f"(not written yet: {', '.join(chain.missing)})" if chain.missing else "")
    apply_style()
    rows = run(test_audio(args.file), args.seconds, args.offline, args.latency)
    print("saved", write_csv(rows))
    print("saved", plot(rows))


if __name__ == "__main__":
    main()
