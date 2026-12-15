"""Entry point of the Windows application (RT-EQ.exe).

* Normal start: opens the GUI (same as ``python main.py``). The .exe has no
  console window, so an error at start-up is shown in a message box and
  written to %LOCALAPPDATA%\\RT-EQ\\error.log instead of disappearing.
* ``RT-EQ.exe --selftest <log file>``: checks the packaged application
  without user interaction (used by the automatic Windows build):
  libraries, audio DLLs, presets, the processing chain and the GUI.
  Exit code 0 = everything OK.

Also runs from the source tree:  python packaging/launcher.py [--selftest log.txt]
"""
from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

if not getattr(sys, "frozen", False):  # from source: make the project importable
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

APP_NAME = "RT-EQ"


def log_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home())
    path = Path(base) / APP_NAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def show_error(text: str) -> None:
    """Write the error to a log file and show it in a message box."""
    log = log_dir() / "error.log"
    log.write_text(text, encoding="utf-8")
    try:
        import tkinter as tk
        from tkinter import messagebox
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror(APP_NAME, f"{APP_NAME} could not start.\n\n{text[-1500:]}\n\nLog: {log}")
        root.destroy()
    except Exception:
        pass


def selftest(log_path: str) -> int:
    """Check every part the GUI needs; write a report; return 0 if all passed."""
    lines, ok = [], True

    def check(name, func):
        nonlocal ok
        try:
            lines.append(f"OK    {name}: {func()}")
        except Exception:
            ok = False
            lines.append(f"FAIL  {name}:\n{traceback.format_exc()}")

    def libraries():
        import matplotlib
        import numpy
        import scipy
        return f"numpy {numpy.__version__}, scipy {scipy.__version__}, matplotlib {matplotlib.__version__}"

    def portaudio():
        import sounddevice as sd
        return f"{sd.get_portaudio_version()[1]}, {len(sd.query_devices())} devices"

    def libsndfile():
        import soundfile as sf
        return sf.__libsndfile_version__

    def presets():
        from dsp.chain import PRESETS_PATH, load_presets
        if not PRESETS_PATH.exists():
            raise FileNotFoundError(PRESETS_PATH)
        return ", ".join(load_presets())

    def chain():
        import numpy as np
        from dsp.chain import ProcessingChain
        c = ProcessingChain()
        if c.missing:
            raise RuntimeError(f"missing modules: {c.missing}")
        for name in c.modules:
            c.set_param(f"{name}.bypass", 0)
        x = np.random.default_rng(0).uniform(-0.5, 0.5, (512, 2)).astype(np.float32)
        y = c.process(x)
        if y.shape != x.shape or not np.all(np.isfinite(y)):
            raise RuntimeError("bad output block")
        return ", ".join(c.modules)

    def audio_file():
        import tempfile

        import numpy as np
        import soundfile as sf
        from offline import read_audio
        shapes = []
        for ext, fmt in ((".wav", "WAV"), (".mp3", "MP3")):
            path = Path(tempfile.gettempdir()) / f"rt_eq_selftest{ext}"
            tone = 0.1 * np.sin(2 * np.pi * 440 * np.arange(4800) / 48000).astype(np.float32)
            sf.write(path, tone, 48000, format=fmt)                  # mono, 48 kHz
            shapes.append(f"{fmt} {read_audio(str(path)).shape}")
            path.unlink()
        return "read/resample ok: " + ", ".join(shapes)

    def gui():
        import tkinter as tk

        from gui.app import EqualizerApp
        root = tk.Tk()
        app = EqualizerApp(root)
        app.load_preset("Rock")
        root.update()
        app.close()
        return "window built and closed"

    for name, func in [("libraries", libraries), ("PortAudio", portaudio),
                       ("libsndfile", libsndfile), ("presets", presets),
                       ("processing chain", chain), ("audio file", audio_file), ("GUI", gui)]:
        check(name, func)
    lines.append("RESULT: " + ("PASS" if ok else "FAIL"))
    Path(log_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0 if ok else 1


def redirect_output() -> None:
    """A windowed .exe has no console: sys.stdout / sys.stderr are None.
    Send warnings and tracebacks (e.g. from the audio callback) to a log file."""
    if sys.stdout is None or sys.stderr is None:
        stream = open(log_dir() / "output.log", "w", encoding="utf-8", buffering=1)
        sys.stdout = sys.stdout or stream
        sys.stderr = sys.stderr or stream


def main() -> None:
    redirect_output()
    if "--selftest" in sys.argv:
        i = sys.argv.index("--selftest")
        log = sys.argv[i + 1] if len(sys.argv) > i + 1 else str(log_dir() / "selftest.log")
        sys.exit(selftest(log))
    try:
        from gui.app import main as gui_main
        gui_main()
    except Exception:
        show_error(traceback.format_exc())
        sys.exit(1)


if __name__ == "__main__":
    main()
