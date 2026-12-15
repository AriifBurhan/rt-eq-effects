"""Tkinter GUI for the real-time equalizer and effects processor.

    python main.py

Rules (README sections 7 and 9):
* The GUI only talks to ``chain.set_param / get_param / param_specs /
  load_preset`` and to the ``AudioEngine``. It never touches DSP internals.
  (The EQ curve uses ``GraphicEQ.frequency_response``, which exists for this.)
* Effect sliders are generated from ``chain.param_specs()``: a new parameter
  in a module appears in the GUI without changing this file.
* Nothing here blocks the audio thread: slider callbacks only call
  ``set_param`` (which only moves smoother targets), and the displays are
  refreshed with ``root.after`` timers on the GUI thread. The spectrum is
  drawn with matplotlib "blitting" (only the line is redrawn), which keeps
  the GUI thread from holding Python's GIL for long.
"""
from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import matplotlib

matplotlib.use("TkAgg")
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from analysis.plot_style import COLORS, FREQ_TICK_LABELS, FREQ_TICKS, apply_style
from dsp.chain import ProcessingChain, load_presets
from dsp.common import BLOCK_SIZE, FS, ParamSpec
from dsp.eq import BAND_FREQS, N_BANDS
from realtime.engine import AudioEngine

BLOCK_SIZES = (128, 256, 512, 1024)
SPECTRUM_MS = 50          # ~20 frames per second
STATUS_MS = 500
TOGGLES = {"correction", "limiter"}         # 0/1 parameters shown as check boxes
EFFECTS = ("distortion", "chorus", "flanger", "echo", "reverb")
EQ_FREQS = np.geomspace(20, 20000, 300)
SPECTRUM_FFT = 4096
METER_FLOOR_DB = -60.0
METER_WIDTH = 160


def slider_resolution(spec: ParamSpec) -> float:
    """About 200 steps over the range, rounded to a 'nice' number."""
    step = (spec.maximum - spec.minimum) / 200.0
    return float(10 ** np.floor(np.log10(step)))


class EqualizerApp:
    """Main window: source/transport bar, EQ, effects, output, spectrum, status."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.chain = ProcessingChain()
        self.engine = AudioEngine(self.chain, block_size=BLOCK_SIZE)
        self.presets = load_presets()
        self.file_path: str | None = None
        self.vars: dict[str, tk.Variable] = {}   # "module.param" -> tk variable
        self._updating = True                     # True while widgets are built / follow a preset
        self._ab_saved: dict[str, float] | None = None
        self._prev_stats = self.engine.stats()
        self._spectrum_db = np.full(SPECTRUM_FFT // 2 + 1, -100.0)
        self._peak_db = METER_FLOOR_DB

        apply_style()
        root.title("Real-Time Graphic Equalizer and Effects")
        root.protocol("WM_DELETE_WINDOW", self.close)
        self._build_transport(root)
        # Layout: [EQ | output] on top, the effects in one row, the spectrum below.
        self._build_status(root)          # packed first so it always keeps its line
        body = ttk.Frame(root, padding=6)
        body.pack(fill="both", expand=True)
        top = ttk.Frame(body)
        top.pack(fill="x")
        self._build_eq(top)
        self._build_output(top)
        effects = ttk.Frame(body)
        effects.pack(fill="x", pady=(6, 0))
        self._build_effects(effects)
        self._build_spectrum(body)
        self._updating = False
        self.update_eq_curve()
        root.after(SPECTRUM_MS, self._tick_spectrum)
        root.after(STATUS_MS, self._tick_status)

    # ------------------------------------------------------------ widgets
    def _build_transport(self, root: tk.Tk) -> None:
        bar = ttk.Frame(root, padding=6)
        bar.pack(fill="x")
        self.source = tk.StringVar(value="file")
        ttk.Radiobutton(bar, text="File", variable=self.source, value="file").pack(side="left")
        ttk.Button(bar, text="Open…", command=self.choose_file).pack(side="left", padx=4)
        self.file_label = ttk.Label(bar, text="no file", width=24)
        self.file_label.pack(side="left")
        ttk.Radiobutton(bar, text="Microphone", variable=self.source, value="input").pack(side="left", padx=8)
        ttk.Button(bar, text="▶ Play", command=self.play).pack(side="left", padx=4)
        ttk.Button(bar, text="■ Stop", command=self.stop).pack(side="left")

        ttk.Label(bar, text="Block size").pack(side="left", padx=(16, 4))
        self.block = tk.StringVar(value=str(BLOCK_SIZE))
        box = ttk.Combobox(bar, textvariable=self.block, values=[str(b) for b in BLOCK_SIZES],
                           width=6, state="readonly")
        box.pack(side="left")
        box.bind("<<ComboboxSelected>>", lambda e: self.engine.set_block_size(int(self.block.get())))

        ttk.Label(bar, text="Preset").pack(side="left", padx=(16, 4))
        self.preset = tk.StringVar(value="Flat")
        pbox = ttk.Combobox(bar, textvariable=self.preset, values=list(self.presets),
                            width=14, state="readonly")
        pbox.pack(side="left")
        pbox.bind("<<ComboboxSelected>>", lambda e: self.load_preset(self.preset.get()))

        self.ab = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text="A/B: original sound", variable=self.ab,
                        command=self.toggle_ab).pack(side="left", padx=16)

    def _param_var(self, path: str, toggle: bool = False) -> tk.Variable:
        """A tk variable bound to a chain parameter: moving the widget calls set_param."""
        var = tk.IntVar() if toggle else tk.DoubleVar()
        var.set(self._widget_value(path, toggle))
        var.trace_add("write", lambda *_: self._on_widget(path, var))
        self.vars[path] = var
        return var

    def _widget_value(self, path: str, toggle: bool):
        """Check boxes need an int (1, not 1.0) to show as checked."""
        value = self.chain.get_param(path)
        return int(round(value)) if toggle else value

    def _on_widget(self, path: str, var: tk.Variable) -> None:
        if self._updating:
            return
        self.chain.set_param(path, float(var.get()))
        if path.startswith("eq."):
            self.update_eq_curve()

    def _build_eq(self, parent: ttk.Frame) -> None:
        frame = ttk.LabelFrame(parent, text="Graphic equalizer", padding=6)
        frame.pack(side="left", fill="y")
        sliders = ttk.Frame(frame)
        sliders.pack(side="left")
        for i in range(N_BANDS):
            col = ttk.Frame(sliders)
            col.pack(side="left", padx=1)
            var = self._param_var(f"eq.band_{i}_gain_db")
            tk.Scale(col, variable=var, from_=12, to=-12, resolution=0.5, length=170,
                     showvalue=True, width=12, sliderlength=18).pack()
            ttk.Label(col, text=FREQ_TICK_LABELS[i]).pack()
        controls = ttk.Frame(frame)
        controls.pack(side="left", padx=6, fill="y")
        ttk.Label(controls, text="Q").pack()
        tk.Scale(controls, variable=self._param_var("eq.q"), from_=4.0, to=0.5, resolution=0.01,
                 length=130, width=12).pack()
        ttk.Checkbutton(controls, text="Correction",
                        variable=self._param_var("eq.correction", toggle=True)).pack(pady=4)
        ttk.Checkbutton(controls, text="On", variable=self._bypass_var("eq")).pack()
        ttk.Button(controls, text="Reset", command=self.reset_eq).pack(pady=4)

        fig = Figure(figsize=(3.7, 2.5), dpi=90)
        self.eq_ax = fig.add_subplot()
        self._style_freq_axis(self.eq_ax)
        self.eq_ax.set_ylim(-15, 15)
        self.eq_ax.set_ylabel("Magnitude (dB)")
        self.eq_line, = self.eq_ax.plot(EQ_FREQS, np.zeros_like(EQ_FREQS), color=COLORS[0])
        self.eq_points, = self.eq_ax.plot(BAND_FREQS, np.zeros(N_BANDS), "o", color="#0b0b0b",
                                          markersize=4)
        self.eq_canvas = FigureCanvasTkAgg(fig, master=frame)
        self.eq_canvas.get_tk_widget().pack(side="left", fill="both", expand=True)

    def _bypass_var(self, module: str) -> tk.IntVar:
        """'On' check box: checked = not bypassed."""
        var = tk.IntVar(value=int(not self.chain.get_param(f"{module}.bypass")))
        var.trace_add("write", lambda *_: None if self._updating else
                      self.chain.set_param(f"{module}.bypass", 1 - var.get()))
        self.vars[f"{module}.on"] = var
        return var

    def _build_effects(self, parent: ttk.Frame) -> None:
        specs = self.chain.param_specs()
        for module in EFFECTS:
            if module not in specs:
                continue
            frame = ttk.LabelFrame(parent, text=module.capitalize(), padding=4)
            frame.pack(side="left", fill="y", padx=(0, 4))
            ttk.Checkbutton(frame, text="On", variable=self._bypass_var(module)).grid(
                row=0, column=0, sticky="w")
            for row, spec in enumerate(specs[module], start=1):
                self._spec_slider(frame, module, spec, row)

    def _spec_slider(self, frame: ttk.Frame, module: str, spec: ParamSpec, row: int,
                     length: int = 120, stacked: bool = False) -> None:
        """One labelled slider built only from a ParamSpec (label above it if ``stacked``)."""
        path = f"{module}.{spec.name}"
        label = spec.label or spec.name
        if spec.name in TOGGLES:
            ttk.Checkbutton(frame, text=label, variable=self._param_var(path, toggle=True)).grid(
                row=row, column=0, columnspan=2, sticky="w")
            return
        unit = f" ({spec.unit})" if spec.unit else ""
        ttk.Label(frame, text=label + unit, width=0 if stacked else 11).grid(
            row=row, column=0, columnspan=2 if stacked else 1, sticky="sw")
        scale = tk.Scale(frame, variable=self._param_var(path), from_=spec.minimum, to=spec.maximum,
                         resolution=slider_resolution(spec), orient="horizontal", length=length,
                         width=9, sliderlength=12, font=("TkDefaultFont", 8))
        if stacked:
            scale.grid(row=row + 1, column=0, columnspan=2, sticky="w")
        else:
            scale.grid(row=row, column=1)

    def _build_output(self, parent: ttk.Frame) -> None:
        frame = ttk.LabelFrame(parent, text="Output", padding=6)
        frame.pack(side="left", fill="both", expand=True, padx=(6, 0))
        ttk.Checkbutton(frame, text="On", variable=self._bypass_var("output")).grid(
            row=0, column=0, sticky="w")
        for k, spec in enumerate(self.chain.param_specs().get("output", [])):
            self._spec_slider(frame, "output", spec, 1 + 2 * k, length=150, stacked=True)
        self.meter = tk.Canvas(frame, width=METER_WIDTH, height=16, bg="#1a1a19", highlightthickness=0)
        self.meter.grid(row=10, column=0, columnspan=2, pady=(12, 0))
        self.meter_bar = self.meter.create_rectangle(0, 0, 0, 16, fill=COLORS[2], width=0)
        self.meter_text = ttk.Label(frame, text="peak -inf dBFS")
        self.meter_text.grid(row=11, column=0, columnspan=2)

    def _build_spectrum(self, parent: ttk.Frame) -> None:
        frame = ttk.LabelFrame(parent, text="Output spectrum", padding=4)
        frame.pack(fill="both", expand=True, pady=(6, 0))
        fig = Figure(figsize=(12.0, 2.2), dpi=90)
        self.sp_ax = fig.add_subplot()
        self._style_freq_axis(self.sp_ax)
        self.sp_ax.set_ylim(-100, 0)
        self.sp_ax.set_ylabel("Level (dB)")
        self._sp_freqs = np.fft.rfftfreq(SPECTRUM_FFT, 1.0 / FS)
        self._sp_window = None
        self.sp_line, = self.sp_ax.plot(self._sp_freqs[1:], self._spectrum_db[1:], color=COLORS[0],
                                        linewidth=1.0, animated=True)
        self.sp_canvas = FigureCanvasTkAgg(fig, master=frame)
        self.sp_canvas.get_tk_widget().pack(fill="both", expand=True)
        self._sp_background = None
        self.sp_canvas.mpl_connect("draw_event", self._on_spectrum_draw)

    def _build_status(self, root: tk.Tk) -> None:
        self.status = ttk.Label(root, text="stopped", anchor="w", padding=(8, 2))
        self.status.pack(fill="x", side="bottom")

    @staticmethod
    def _style_freq_axis(ax) -> None:
        ax.set_xscale("log")
        ax.set_xlim(20, 20000)
        ax.set_xticks(FREQ_TICKS, FREQ_TICK_LABELS)
        ax.minorticks_off()
        ax.set_xlabel("Frequency (Hz)")

    # ------------------------------------------------------------ actions
    def choose_file(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("Audio", "*.wav *.flac *.mp3 *.ogg *.aiff"),
                                                     ("All files", "*.*")])
        if path:
            self.file_path = path
            self.file_label.config(text=path.split("/")[-1][-24:])
            self.source.set("file")

    def play(self) -> None:
        try:
            if self.source.get() == "input":
                self.engine.start_input()
            elif self.file_path:
                self.engine.start_file(self.file_path, loop=True)
            else:
                messagebox.showinfo("No file", "Choose an audio file first (Open…).")
                return
        except Exception as err:  # device problems, unreadable files, ...
            messagebox.showerror("Cannot start audio", str(err))
            return
        self._prev_stats = self.engine.stats()

    def stop(self) -> None:
        self.engine.stop()

    def load_preset(self, name: str) -> None:
        if self.ab.get():
            self.ab.set(False)
            self.toggle_ab()
        skipped = self.chain.load_preset(self.presets[name])
        if skipped:
            messagebox.showwarning("Preset", "Not available: " + ", ".join(skipped))
        self.refresh_widgets()

    def reset_eq(self) -> None:
        for i in range(N_BANDS):
            self.chain.set_param(f"eq.band_{i}_gain_db", 0.0)
        self.refresh_widgets()

    def toggle_ab(self) -> None:
        """A/B: bypass the whole chain to hear the original, then restore."""
        if self.ab.get():
            self._ab_saved = {m: self.chain.get_param(f"{m}.bypass") for m in self.chain.modules}
            for m in self.chain.modules:
                self.chain.set_param(f"{m}.bypass", 1)
        elif self._ab_saved is not None:
            for m, value in self._ab_saved.items():
                self.chain.set_param(f"{m}.bypass", value)
            self._ab_saved = None

    def refresh_widgets(self) -> None:
        """Move every widget to the chain's current values (after a preset)."""
        self._updating = True
        try:
            for path, var in self.vars.items():
                if path.endswith(".on"):
                    var.set(int(not self.chain.get_param(path[:-3] + ".bypass")))
                else:
                    var.set(self._widget_value(path, isinstance(var, tk.IntVar)))
        finally:
            self._updating = False
        self.update_eq_curve()

    def update_eq_curve(self) -> None:
        eq = self.chain.modules.get("eq")
        if eq is None:
            return
        self.eq_line.set_ydata(eq.frequency_response(EQ_FREQS))
        self.eq_points.set_ydata([self.chain.get_param(f"eq.band_{i}_gain_db") for i in range(N_BANDS)])
        self.eq_canvas.draw_idle()

    def close(self) -> None:
        self.engine.stop()
        self.root.destroy()

    # ------------------------------------------------------------ timers
    def _on_spectrum_draw(self, event) -> None:
        self._sp_background = self.sp_canvas.copy_from_bbox(self.sp_ax.bbox)
        self.sp_ax.draw_artist(self.sp_line)

    def _tick_spectrum(self) -> None:
        """~20 fps: spectrum of the last output block + peak meter."""
        block = self.engine.last_output_block
        if self.engine.running and len(block):
            mono = block.mean(axis=1)
            if self._sp_window is None or len(self._sp_window) != len(mono):
                self._sp_window = np.hanning(len(mono))
                self._sp_norm = np.sum(self._sp_window) / 2
            mag = np.abs(np.fft.rfft(mono * self._sp_window, SPECTRUM_FFT)) / self._sp_norm
            new_db = 20 * np.log10(np.maximum(mag, 1e-6))
            self._spectrum_db = np.maximum(new_db, self._spectrum_db - 3.0)   # fall 60 dB/s
            peak = 20 * np.log10(max(float(np.max(np.abs(block))), 1e-6))
        else:
            self._spectrum_db = self._spectrum_db - 3.0
            peak = METER_FLOOR_DB
        self._peak_db = max(peak, self._peak_db - 1.0)                       # meter falls 20 dB/s
        self._draw_spectrum()
        self._draw_meter()
        self.root.after(SPECTRUM_MS, self._tick_spectrum)

    def _draw_spectrum(self) -> None:
        self.sp_line.set_ydata(self._spectrum_db[1:])
        if self._sp_background is None:
            self.sp_canvas.draw()
            return
        self.sp_canvas.restore_region(self._sp_background)
        self.sp_ax.draw_artist(self.sp_line)
        self.sp_canvas.blit(self.sp_ax.bbox)

    def _draw_meter(self) -> None:
        frac = np.clip((self._peak_db - METER_FLOOR_DB) / -METER_FLOOR_DB, 0, 1)
        color = COLORS[7] if self._peak_db > -1.5 else COLORS[3] if self._peak_db > -6 else COLORS[2]
        self.meter.coords(self.meter_bar, 0, 0, METER_WIDTH * frac, 16)
        self.meter.itemconfig(self.meter_bar, fill=color)
        text = "peak -inf dBFS" if self._peak_db <= METER_FLOOR_DB else f"peak {self._peak_db:5.1f} dBFS"
        self.meter_text.config(text=text)

    def _tick_status(self) -> None:
        now = self.engine.stats()
        if self.engine.running:
            d_audio = now["audio_time_s"] - self._prev_stats["audio_time_s"]
            rtf = (now["proc_time_s"] - self._prev_stats["proc_time_s"]) / d_audio if d_audio else 0
            self.status.config(text=f"playing   block {self.engine.block_size}   RTF {rtf:.3f}   "
                                    f"max RTF {now['rtf_max']:.2f}   underruns {now['underruns']}   "
                                    f"latency {now['latency_ms']:.1f} ms")
        else:
            self.status.config(text=f"stopped   block {self.engine.block_size}")
        self._prev_stats = now
        self.root.after(STATUS_MS, self._tick_status)


def main() -> None:
    root = tk.Tk()
    EqualizerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
