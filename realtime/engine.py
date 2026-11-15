"""AudioEngine: runs the ProcessingChain in real time with sounddevice (README section 9).

How it works
------------
The sound card asks for audio in blocks of ``block_size`` samples. For every
block, PortAudio calls our *callback* on its own high-priority audio thread.
The callback must return before the card runs out of samples, otherwise the
card plays silence: an *underrun* (audible as a click or a dropout).

So the callback only does the minimum:
  1. cut the next block (from the file in memory, or the input buffer),
  2. ``chain.process(block)``,
  3. measure how long that took (``time.perf_counter``),
  4. count underruns reported by PortAudio.
No file reading, printing, sleeping or locks happen there. The file is read
into memory before the stream starts.

Real-time factor (RTF) = processing time / block duration (block_size / fs).
RTF < 1 means we keep up; the target is a mean RTF below 0.3.

Command line test (prints statistics once per second, outside the callback):

    python -m realtime.engine audio/test.wav --block 512 --preset Rock
    python -m realtime.engine --input --block 256      # microphone -> speakers
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from dsp.chain import ProcessingChain, load_presets
from dsp.common import BLOCK_SIZE, DTYPE, FS, N_CHANNELS
from offline import read_audio

try:  # PortAudio may be missing (e.g. on a server); offline tools still work.
    import sounddevice as sd
except OSError as err:  # pragma: no cover - depends on the machine
    sd = None
    _SD_ERROR = err

RTF_HISTORY = 4096  # per-block RTF values kept for statistics (ring buffer)

# Python lets only one thread run Python code at a time (the GIL). By default
# a busy thread (e.g. the GUI redrawing the spectrum) keeps it for up to 5 ms
# before the audio callback gets a turn, which made blocks miss their
# deadline in our tests (RTF > 1 -> underrun -> click). While a stream runs we
# ask Python to switch every 0.5 ms instead.
SWITCH_INTERVAL_S = 0.0005


def require_sounddevice() -> None:
    if sd is None:
        raise RuntimeError(f"sounddevice / PortAudio is not available: {_SD_ERROR}")


class AudioEngine:
    """Plays a file (or the input device) through ``chain`` in real time."""

    def __init__(self, chain: ProcessingChain, fs: int = FS, block_size: int = BLOCK_SIZE,
                 latency: str | float = "low"):
        """``latency`` is PortAudio's suggested device latency: "low", "high" or seconds.

        sounddevice defaults to "high" (large, safe device buffers, ~35 ms or
        more). For live playing we want "low"; use "high" if underruns occur.
        """
        self.chain = chain
        self.fs = fs
        self.block_size = block_size
        self.latency = latency
        self.last_output_block = np.zeros((block_size, N_CHANNELS), dtype=DTYPE)  # for the GUI
        self._stream = None
        self._saved_switch_interval = None
        self._audio = np.zeros((0, N_CHANNELS), dtype=DTYPE)
        self._pos = 0
        self._loop = True
        self._mode = None            # "file" or "input": what to restart in set_block_size
        self._input_device = None
        self.finished = False
        self.reset_stats()

    # ------------------------------------------------------------ control
    def start_file(self, path: str, loop: bool = True) -> None:
        """Read the whole file into memory, then play it through the chain."""
        self.start_array(read_audio(path), loop)

    def start_array(self, audio: np.ndarray, loop: bool = True) -> None:
        """Play an (N, C) float32 array through the chain."""
        require_sounddevice()
        self.stop()
        self._prepare(audio, loop)
        self._open_file_stream()

    def _open_file_stream(self) -> None:
        self._mode = "file"
        self._stream = sd.OutputStream(
            samplerate=self.fs, blocksize=self.block_size, channels=N_CHANNELS,
            dtype="float32", latency=self.latency, callback=self._file_callback,
            finished_callback=self._on_finished)
        self._start_stream()

    def _prepare(self, audio: np.ndarray, loop: bool) -> None:
        """Load the audio and clear all state (no sound card needed, used by tests)."""
        self._audio = np.ascontiguousarray(audio, dtype=DTYPE)
        self._pos = 0
        self._loop = loop
        self.finished = False
        self.reset_stats()
        self.chain.reset()

    def start_input(self, device=None) -> None:
        """Microphone / instrument input -> chain -> output device."""
        require_sounddevice()
        self.stop()
        in_device = device if device is not None else sd.default.device[0]
        in_channels = min(N_CHANNELS, int(sd.query_devices(in_device, "input")["max_input_channels"]))
        self._mode = "input"
        self._input_device = device
        self.finished = False
        self.reset_stats()
        self.chain.reset()
        self._stream = sd.Stream(
            samplerate=self.fs, blocksize=self.block_size, device=(device, None),
            channels=(in_channels, N_CHANNELS), dtype="float32", latency=self.latency,
            callback=self._input_callback, finished_callback=self._on_finished)
        self._start_stream()

    def _start_stream(self) -> None:
        self._saved_switch_interval = sys.getswitchinterval()
        sys.setswitchinterval(SWITCH_INTERVAL_S)
        self._stream.start()

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        if self._saved_switch_interval is not None:
            sys.setswitchinterval(self._saved_switch_interval)
            self._saved_switch_interval = None

    def set_block_size(self, block_size: int) -> None:
        """Change the block size; a running stream is restarted where it was
        (the file keeps its position, the filter states are kept)."""
        was_running = self.running
        self.stop()
        self.block_size = block_size
        if not was_running:
            return
        if self._mode == "file":
            self._open_file_stream()
        elif self._mode == "input":
            self.start_input(self._input_device)

    @property
    def running(self) -> bool:
        return self._stream is not None and self._stream.active

    # ---------------------------------------------------------- statistics
    def reset_stats(self) -> None:
        self._blocks = 0
        self._underruns = 0
        self._overflows = 0
        self._proc_time = 0.0       # seconds spent in chain.process
        self._audio_time = 0.0      # seconds of audio produced
        self._rtf_max = 0.0
        self._rtf_history = np.zeros(RTF_HISTORY)

    def device_latency_ms(self) -> float:
        """stream.latency: what PortAudio reports for the device buffers (in + out)."""
        if self._stream is None:
            return float("nan")
        return 1000.0 * float(np.sum(self._stream.latency))

    def stats(self) -> dict:
        """Statistics for the GUI / command line. Safe to call from any thread."""
        block_ms = 1000.0 * self.block_size / self.fs
        return {
            "rtf": self._proc_time / self._audio_time if self._audio_time else 0.0,
            "rtf_max": self._rtf_max,
            "underruns": self._underruns,
            "overflows": self._overflows,
            "blocks": self._blocks,
            "block_ms": block_ms,
            "device_latency_ms": self.device_latency_ms(),
            "latency_ms": self.device_latency_ms() + block_ms,
            "proc_time_s": self._proc_time,
            "audio_time_s": self._audio_time,
        }

    def recent_rtf(self, n_blocks: int) -> np.ndarray:
        """RTF of the last ``n_blocks`` blocks (at most RTF_HISTORY), oldest first."""
        n = min(n_blocks, self._blocks, RTF_HISTORY)
        end = self._blocks
        return self._rtf_history[np.arange(end - n, end) % RTF_HISTORY]

    # ------------------------------------------------------ audio thread
    def _next_file_block(self, frames: int) -> np.ndarray:
        """Cut the next ``frames`` samples from the file (wrapping when looping)."""
        start, end = self._pos, self._pos + frames
        n_total = len(self._audio)
        if end <= n_total:
            block = self._audio[start:end]
        elif self._loop:
            block = np.take(self._audio, np.arange(start, end), axis=0, mode="wrap")
        else:  # last block: pad with silence
            block = np.zeros((frames, N_CHANNELS), dtype=DTYPE)
            block[:max(0, n_total - start)] = self._audio[start:n_total]
        self._pos = end % n_total if self._loop else end
        return block

    def _record(self, t0: float, frames: int) -> None:
        """Bookkeeping at the end of a callback: RTF of this block."""
        elapsed = time.perf_counter() - t0
        rtf = elapsed * self.fs / frames
        self._rtf_history[self._blocks % RTF_HISTORY] = rtf
        self._rtf_max = max(self._rtf_max, rtf)
        self._proc_time += elapsed
        self._audio_time += frames / self.fs
        self._blocks += 1

    def _file_callback(self, outdata, frames, time_info, status) -> None:
        t0 = time.perf_counter()
        if status.output_underflow:
            self._underruns += 1
        y = self.chain.process(self._next_file_block(frames))
        outdata[:] = y
        self.last_output_block = y
        self._record(t0, frames)
        if not self._loop and self._pos >= len(self._audio):
            raise sd.CallbackStop  # tells PortAudio to finish after this block

    def _input_callback(self, indata, outdata, frames, time_info, status) -> None:
        t0 = time.perf_counter()
        if status.output_underflow:
            self._underruns += 1
        if status.input_overflow:
            self._overflows += 1
        x = indata if indata.shape[1] == N_CHANNELS else np.repeat(indata, N_CHANNELS, axis=1)
        y = self.chain.process(x)
        outdata[:] = y
        self.last_output_block = y
        self._record(t0, frames)

    def _on_finished(self) -> None:
        self.finished = True


# ------------------------------------------------------------- command line

def format_stats(engine: AudioEngine, prev: dict, now: dict, elapsed_s: float) -> str:
    """One status line for the last second (computed outside the callback)."""
    d_proc = now["proc_time_s"] - prev["proc_time_s"]
    d_audio = now["audio_time_s"] - prev["audio_time_s"]
    window = engine.recent_rtf(now["blocks"] - prev["blocks"])
    rtf_max = float(window.max()) if len(window) else 0.0
    return (f"t={elapsed_s:5.1f} s  RTF mean {d_proc / d_audio if d_audio else 0:.3f}"
            f"  max {rtf_max:.3f}  underruns {now['underruns']}"
            f"  latency {now['latency_ms']:.1f} ms")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Play audio through the chain in real time.")
    p.add_argument("file", nargs="?", help="audio file to play (omit with --input)")
    p.add_argument("--input", action="store_true", help="use the input device instead of a file")
    p.add_argument("--device", type=int, default=None, help="input device index (see --list)")
    p.add_argument("--list", action="store_true", help="list audio devices and exit")
    p.add_argument("--block", type=int, default=BLOCK_SIZE, help="block size in samples")
    p.add_argument("--latency", default="low", choices=["low", "high"],
                   help="device buffer size requested from PortAudio (default: low)")
    p.add_argument("--preset", default="Flat", help="preset name")
    p.add_argument("--seconds", type=float, default=None, help="stop after this many seconds")
    args = p.parse_args(argv)

    require_sounddevice()
    if args.list:
        print(sd.query_devices())
        return
    if not args.input and not args.file:
        p.error("give an audio file or --input")

    chain = ProcessingChain()
    skipped = chain.load_preset(load_presets()[args.preset])
    if skipped:
        print(f"note: modules not implemented yet, ignored: {', '.join(skipped)}", file=sys.stderr)
    engine = AudioEngine(chain, block_size=args.block, latency=args.latency)
    if args.input:
        engine.start_input(args.device)
    else:
        engine.start_file(args.file, loop=args.seconds is not None)

    print(f"block {args.block} samples = {1000 * args.block / FS:.1f} ms, Ctrl+C to stop")
    t_start = time.perf_counter()
    prev = engine.stats()
    try:
        while engine.running and not engine.finished:
            time.sleep(1.0)  # main thread: printing is allowed here
            now = engine.stats()
            elapsed = time.perf_counter() - t_start
            print(format_stats(engine, prev, now, elapsed))
            prev = now
            if args.seconds is not None and elapsed >= args.seconds:
                break
    except KeyboardInterrupt:
        pass
    finally:
        engine.stop()
    s = engine.stats()
    print(f"total: {s['blocks']} blocks, mean RTF {s['rtf']:.3f}, max RTF {s['rtf_max']:.3f}, "
          f"underruns {s['underruns']}")


if __name__ == "__main__":
    main()
