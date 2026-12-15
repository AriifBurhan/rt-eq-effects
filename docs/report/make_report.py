"""Build the project report (Word) from the course template and the measured results.

    pip install python-docx
    python -m analysis.run_all                 # (or with --file ... --device on the sound card)
    python docs/report/diagrams.py
    python docs/report/make_report.py          # -> docs/report/Project_Report.docx

All numbers in the tables are read from results/*.csv, so the report always
matches the latest measurements. Text highlighted in yellow must be completed
or confirmed by the team (for example values that can only be measured on the
presentation computer's sound card).
"""
from __future__ import annotations

import copy
import csv
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
TEMPLATE = HERE / "Project_Report_Template.docx"
OUTPUT = HERE / "Project_Report.docx"
TEXT_WIDTH_CM = 14.6

TITLE = "Real-Time Graphic Equalizer and Audio Effects Processor for Music"
MEMBERS = ["Arif Burhan Kahya – 2022401072", "Ömer Deveci – 2022401225"]


# =================================================================== data

def read_csv(name: str) -> list[dict]:
    with open(RESULTS / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(value: str, digits: int = 2) -> str:
    v = float(value)
    return "–" if v != v else f"{v:.{digits}f}"     # nan -> en dash


# ============================================================ document

class Report:
    """Small helper around python-docx that uses the template's styles."""

    def __init__(self, template: Path):
        self.doc = Document(str(template))
        body = self.doc.element.body
        for child in list(body):
            if child.tag != qn("w:sectPr"):
                body.remove(child)
        self.n_fig = 0
        self.n_tab = 0
        self.listening_table = 0
        # Look styles up by id: LibreOffice saves the names as "Heading 1",
        # which python-docx would not find by name.
        self._styles = {st.style_id: st for st in self.doc.styles}

    def par(self, style_id: str):
        return self.doc.add_paragraph(style=self._styles[style_id])

    # ---------------------------------------------------------- text
    def _runs(self, par, text: str, size: float = 12, highlight: bool = False) -> None:
        """Add text with **bold**, ~italic~ and `code` markup."""
        for part in re.split(r"(\*\*[^*]+\*\*|`[^`]+`|~[^~]+~)", text):
            if not part:
                continue
            bold = part.startswith("**")
            code = part.startswith("`")
            italic = part.startswith("~") and part.endswith("~") and len(part) > 2
            if bold:
                part = part[2:-2]
            elif code or italic:
                part = part[1:-1]
            run = par.add_run(part)
            run.font.size = Pt(size - 1 if code else size)
            run.bold = bold or None
            run.italic = italic or None
            if code:
                run.font.name = "Courier New"
            if highlight:
                run.font.highlight_color = WD_COLOR_INDEX.YELLOW

    def title(self, text: str) -> None:
        p = self.par("Heading1")
        p.paragraph_format.left_indent = Cm(0)
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.space_after = Pt(12)
        run = p.add_run(text.upper())
        run.font.size = Pt(18)

    def label(self, text: str) -> None:
        """Bold 14 pt line, as 'Project Members' in the template."""
        p = self.par("Normal")
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(4)
        run = p.add_run(text)
        run.bold = True
        run.font.size = Pt(14)

    def h1(self, text: str) -> None:
        p = self.par("Heading2")
        p.paragraph_format.space_before = Pt(16)
        p.paragraph_format.space_after = Pt(6)
        p.add_run(text).font.size = Pt(14)

    def h2(self, text: str) -> None:
        p = self.par("Heading3")
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(4)
        p.add_run(text).font.size = Pt(12)

    def h3(self, text: str) -> None:
        p = self.par("BodyText")
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.keep_with_next = True
        run = p.add_run(text)
        run.bold = True
        run.italic = True

    def p(self, text: str, highlight: bool = False) -> None:
        par = self.par("BodyText")
        par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        par.paragraph_format.space_after = Pt(6)
        self._runs(par, text, highlight=highlight)

    def plain_line(self, text: str) -> None:
        par = self.par("BodyText")
        par.paragraph_format.space_after = Pt(0)
        self._runs(par, text)

    def bullets(self, items: list[str], numbered: bool = False) -> None:
        for i, item in enumerate(items, 1):
            highlight = item.startswith("!!")
            item = item.lstrip("!")
            par = self.par("BodyText")
            par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            fmt = par.paragraph_format
            fmt.left_indent = Cm(0.9)
            fmt.first_line_indent = Cm(-0.5)
            fmt.space_after = Pt(3)
            self._runs(par, (f"{i}. " if numbered else "• ") + item, highlight=highlight)

    def eq(self, text: str) -> None:
        par = self.par("BodyText")
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.paragraph_format.space_after = Pt(6)
        run = par.add_run(text)
        run.italic = True
        run.font.name = "Cambria Math"
        run.font.size = Pt(11.5)

    # --------------------------------------------------- figures/tables
    def figure(self, path: Path, caption: str, width_cm: float = TEXT_WIDTH_CM) -> None:
        self.n_fig += 1
        par = self.par("BodyText")
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.paragraph_format.keep_with_next = True
        par.paragraph_format.space_before = Pt(6)
        par.add_run().add_picture(str(path), width=Cm(width_cm))
        self._caption(f"Figure {self.n_fig}. {caption}", after=10)

    def _caption(self, text: str, after: float = 4, keep_next: bool = False) -> None:
        par = self.par("BodyText")
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.paragraph_format.space_after = Pt(after)
        par.paragraph_format.keep_with_next = keep_next
        run = par.add_run(text)
        run.italic = True
        run.font.size = Pt(10)

    def table(self, header: list[str], rows: list[list], caption: str,
              widths: list[float] | None = None, size: float = 9.5, center: bool = True) -> None:
        """rows: cell text, or (text, highlight) tuples. Cell text is plain (no markup)."""
        self.n_tab += 1
        self._caption(f"Table {self.n_tab}. {caption}", keep_next=True)
        t = self.doc.add_table(rows=1 + len(rows), cols=len(header))
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        set_borders(t)
        if widths:
            for c, w in enumerate(widths):
                t.columns[c].width = Cm(w)
        last = len(rows)
        for r, values in enumerate([header] + rows):
            if r == 0:
                repeat_header(t.rows[0])
            for c, value in enumerate(values):
                text, highlight = value if isinstance(value, tuple) else (str(value), False)
                cell = t.cell(r, c)
                cell.text = ""
                par = cell.paragraphs[0]
                par.paragraph_format.space_after = Pt(0)
                par.paragraph_format.keep_with_next = r < last      # keep the table on one page
                par.alignment = (WD_ALIGN_PARAGRAPH.CENTER if center and c > 0 else WD_ALIGN_PARAGRAPH.LEFT)
                run = par.add_run(text)
                run.font.size = Pt(size)
                run.bold = r == 0 or None
                if highlight:
                    run.font.highlight_color = WD_COLOR_INDEX.YELLOW
                if r == 0:
                    shade(cell, "E7E6E1")
                if widths:
                    cell.width = Cm(widths[c])
        self.par("BodyText").paragraph_format.space_after = Pt(4)

    def page_break(self) -> None:
        self.doc.add_page_break()

    def save(self, path: Path) -> None:
        self.doc.save(str(path))


def set_borders(table) -> None:
    tbl_pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "4")
        el.set(qn("w:color"), "8C8B85")
        borders.append(el)
    tbl_pr.append(borders)


def repeat_header(row) -> None:
    """Repeat the header row when a table continues on the next page."""
    tr_pr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:tblHeader")
    el.set(qn("w:val"), "true")
    tr_pr.append(el)


def shade(cell, color: str) -> None:
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), color)
    cell._tc.get_or_add_tcPr().append(shd)


TODO = "to be measured"


# ============================================================ sections

def front_matter(r: Report) -> None:
    r.title(TITLE)
    r.label("Project Members")
    for m in MEMBERS:
        r.plain_line(m)

    r.label("Project Members responsibilities")
    r.p("At the start of the project the work was split into two areas. The split and the interface between "
        "the two parts were written down in a project contract (`README.md` in the repository): the audio "
        "format, the common `Processor` interface, parameter names and units, and which files belong to whom. "
        "This allowed both parts to be developed separately and still work together in one processing chain.")
    r.table(
        ["Member", "Area of responsibility", "Main files"],
        [["Arif Burhan Kahya (Person 1)",
          "Graphic equalizer and signal-processing core: common Processor interface and processing chain, "
          "IIR biquad equalizer, band interaction correction, linear-phase FIR comparison, output stage with "
          "limiter, offline file tool and end-to-end check, EQ accuracy analysis, contract tests, Windows "
          "application",
          "dsp/common.py, dsp/chain.py, dsp/eq.py, dsp/eq_fir.py, dsp/output.py, offline.py, "
          "analysis/eq_accuracy.py, analysis/offline_check.py, tests/test_contract.py, tests/test_eq.py, "
          "packaging/"],
         ["Ömer Deveci (Person 2)",
          "Audio effects and real-time system: delay lines, echo, chorus, flanger, Schroeder reverb, "
          "distortion, real-time audio engine, graphical user interface, presets, effect analysis, latency "
          "and CPU load measurement, effect and engine tests",
          "dsp/effects/*.py, realtime/engine.py, gui/app.py, main.py, presets/presets.json, "
          "analysis/effects_ir.py, analysis/latency.py, tests/test_effects.py, tests/test_engine.py"],
         ["Both", "Project proposal, interface contract, shared test signals and plot style, integration, "
                  "listening tests, report, presentation",
          "README.md, CLAUDE.md, tests/signals.py, analysis/plot_style.py, analysis/run_all.py"]],
        "Division of the work.", widths=[3.0, 6.4, 5.2], size=9, center=False)

    r.h3("Third-party and open-source parts")
    r.bullets([
        "Python libraries (used as libraries, not modified): NumPy [13], SciPy [14] (`sosfilt`, `lfilter`, "
        "`firwin2`, `fftconvolve`, `sosfreqz`, `group_delay`, `resample_poly`), matplotlib [15], tkinter, "
        "sounddevice with the PortAudio library [16], soundfile with libsndfile, pytest and PyInstaller [17].",
        "The peaking-filter coefficient formulas are taken from the Audio EQ Cookbook [5].",
        "The reverberator structure follows Schroeder [7]. The comb delays (1557, 1617, 1491 and 1422 samples) "
        "and the all-pass delays (225 and 556 samples) are taken from the public-domain Freeverb algorithm [12].",
        "The band interaction correction is based on the interaction-matrix idea in the literature [4], [11]; "
        "the iterative refinement and its safeguards are our own adaptation.",
        "No source code was copied from other open-source projects.",
    ])

    r.h3("Use of AI")
    r.p("The program code of this project was produced with the AI coding assistant **Claude Code** by "
        "Anthropic [18]. The team wrote the specification: the project proposal, the interface contract "
        "(`README.md`), the rules the assistant had to follow (`CLAUDE.md`: file ownership, real-time rules, "
        "tests, comments that explain the DSP) and a sequence of task prompts for each member's part. Claude Code "
        "generated the source code, the automated tests, the analysis scripts and the figures according to this "
        "specification and explained every part; the results were checked by running the tests, the analysis "
        "scripts and the application.")
    r.p("This report was also drafted with Claude Code from the project's measured results.")
    r.p("[To be confirmed: the report text was reviewed and edited by both members.]", highlight=True)


def problem_statement(r: Report) -> None:
    r.h1("Problem Statement")
    r.p("The same piece of music sounds different on different playback systems and in different rooms: small "
        "speakers lose the bass, headphones may sound too bright, and a dry studio recording can sound lifeless. "
        "Equalizers, which change the level of individual frequency bands, and audio effects such as echo, "
        "reverberation, flanging, chorus and distortion are the standard tools for these problems in music "
        "production, live sound and consumer devices.")
    r.p("These tools must work **in real time**: a musician playing through an effects unit or a listener moving "
        "an equalizer slider expects to hear the change immediately. This adds constraints that offline "
        "processing does not have:")
    r.bullets([
        "the audio must be processed in small blocks as it arrives, and each block must be finished before the "
        "sound card needs the next one;",
        "filters must be causal and keep their internal state from one block to the next, otherwise every block "
        "boundary produces a click;",
        "parameter changes must not cause audible clicks or “zipper noise”;",
        "the latency (the delay between input and output) must stay low.",
    ])
    r.p("The goal of the project was to design and implement a real-time music processor that combines a 10-band "
        "graphic equalizer with a chain of audio effects and a graphical user interface, and to measure the "
        "trade-offs between latency, accuracy and computational cost. A second goal was to apply the core topics "
        "of the course (IIR and FIR filter design, frequency response, phase and group delay, delay lines and "
        "modulation) in a working system that meets real-world timing constraints.")


def introduction(r: Report) -> None:
    r.h1("Introduction")
    r.p("Digital audio effects and equalizers are covered comprehensively by Zölzer [1] and by Reiss and "
        "McPherson [2], who describe the standard filter structures, delay-based effects and nonlinear processing. "
        "The underlying theory of discrete-time filter design, frequency response and phase follows Oppenheim "
        "and Schafer [3].")
    r.p("**Graphic equalizers.** A graphic equalizer divides the audio spectrum into fixed bands, typically one "
        "octave (10 bands) or one third of an octave (31 bands), each with an adjustable gain. Välimäki "
        "and Reiss [4] review equalizer designs and show that the main difficulty is the interaction between "
        "neighbouring bands: the bell-shaped responses overlap, so the combined response deviates from the slider "
        "settings. The most common structure is a cascade of second-order peaking (biquad) filters with the "
        "closed-form coefficients of the Audio EQ Cookbook [5]. Because the dB responses of cascaded filters add "
        "up, the interaction can be described by an interaction matrix evaluated at the band centres; "
        "Välimäki and Liski [11] use such a matrix to compute corrected filter gains for an accurate "
        "cascade graphic equalizer. Rämö et al. [6] proposed a high-precision parallel structure as an "
        "alternative. IIR biquads are preferred in real-time systems because of their low order and low delay, "
        "while linear-phase FIR designs delay the signal by half of the filter length [3], [4].")
    r.p("**Audio effects.** Echo, flanging and chorus are based on delay lines; the latter two modulate the delay "
        "with a low-frequency oscillator (LFO) and need fractional delays, for example by linear interpolation "
        "[1], [2]. Artificial reverberation was introduced by Schroeder [7] using parallel comb filters and "
        "series all-pass filters. Dattorro [8] described practical reverberator designs and Välimäki "
        "et al. [9] reviewed fifty years of reverberation algorithms; Freeverb [12] is a widely used public-domain "
        "implementation of the comb/all-pass structure. Distortion is produced by memoryless nonlinear functions "
        "such as soft clipping with a hyperbolic tangent [2].")
    r.p("**Real-time processing.** Real-time audio software processes the signal in fixed-size buffers delivered "
        "by the sound card. Pirkle [10] describes this block-based plugin structure, including keeping filter "
        "states between buffers and smoothing parameter changes to avoid zipper noise. The buffer (block) size "
        "sets the trade-off between latency and computational load, which we measure directly in our system.")


def methodology(r: Report) -> None:
    r.h1("Methodology")
    r.h2("System overview")
    r.p("The system is written in Python with NumPy and SciPy and uses the sounddevice library (PortAudio) for "
        "audio input and output. Audio is processed at f_s = 44.1 kHz, in stereo, in blocks of N samples "
        "(N = 128 to 1024). Every block passes the same chain of modules (Figure 1): graphic equalizer → "
        "distortion → chorus → flanger → echo → reverb → output stage (gain and "
        "limiter). In the default state all effects are bypassed and all equalizer bands are at 0 dB, so the "
        "chain does not change the sound. No module clips the signal (except the distortion, whose job is "
        "clipping); only the limiter in the output stage keeps the level below 0 dBFS.")
    r.figure(FIGURES / "method_block_diagram.png",
             "Processing chain (top) and the two threads that use it. The audio thread processes one block per "
             "sound-card callback; the GUI thread only changes parameter targets.")
    r.p("Two threads use the chain. The **audio thread** is called by PortAudio for every block: it cuts the next "
        "block, runs the chain, measures the processing time and counts underruns. The **GUI thread** runs the "
        "user interface; moving a slider only sets a target value or a “dirty” flag. Heavy work such "
        "as computing new filter coefficients is done by the audio thread at the start of the next block, and "
        "only after a change.")

    r.h2("Block-based processing contract")
    r.p("All modules derive from a common `Processor` class and follow the same contract, which was fixed in "
        "the first week so that both members could work independently:")
    r.bullets([
        "a block is a NumPy array of shape (N, C), float32, with values in −1 … +1, and the code must "
        "work for any N ≥ 1;",
        "`param_specs()` lists the parameters (name, range, default, unit); the GUI builds its sliders from it;",
        "`set_param()` / `on_param_change()` run on the GUI thread and only update targets or flags;",
        "`reset()` clears all state (filter memories, delay lines, LFO phase);",
        "`_process(x)` runs on the audio thread: no printing, file access, sleeping or locks, the input is not "
        "modified, and the code is vectorized wherever possible.",
    ])
    r.p("The most important rule is **block equivalence**: processing a signal in one piece or in blocks of 64, "
        "512, 1000 or random sizes (starting with blocks of 1, 2, 3 and 7 samples) must give the same output "
        "(maximum difference below 10⁻⁵). An automated test checks this for every module. If a module "
        "passes it, its state is carried correctly across block boundaries and it can be used in real time "
        "without clicks. Figure 2 shows the steps a module performs for each block.")
    r.figure(FIGURES / "method_block_flowchart.png", "Processing of one block inside a module (graphic equalizer).",
             width_cm=9.5)
    r.p("Parameter changes are smoothed with a one-pole smoother with a time constant of τ = 20 ms. Its "
        "output is written in closed form, so it is identical for any block split:")
    r.eq("p[n] = t + (p₀ − t)·aⁿ,   a = exp(−1 / (f_s·τ))")
    r.p("where t is the target value and p₀ the value at the start of the block.")

    r.h2("Graphic equalizer")
    r.p("The equalizer has 10 octave bands with centre frequencies f_k = 31.25·2ᵏ Hz (31.25 Hz … "
        "16 kHz) and gains between −12 and +12 dB. Each band is a peaking biquad with the Audio EQ Cookbook "
        "coefficients [5]:")
    r.eq("A = 10^(G/40),   ω₀ = 2πf₀/f_s,   α = sin(ω₀)/(2Q)")
    r.eq("H(z) = [(1 + αA) − 2cosω₀·z⁻¹ + (1 − αA)z⁻²] / "
         "[(1 + α/A) − 2cosω₀·z⁻¹ + (1 − α/A)z⁻²]")
    r.p("At the centre frequency the gain is exactly G dB; at DC and at the Nyquist frequency it is 0 dB. For "
        "G = 0 the numerator equals the denominator, so a flat equalizer is an exact identity. The default "
        "Q = 1.41 gives a bandwidth of about one octave. The 10 biquads are run as a cascade of second-order "
        "sections with `scipy.signal.sosfilt`, which processes all bands and both channels in one vectorized "
        "call. The filter state (two values per section and channel) is kept between blocks. The total response "
        "is the product of the band responses, i.e. the sum of their dB responses.")

    r.h2("Band interaction correction")
    r.p("Because the dB responses add up, the response at the 10 band centres is approximately linear in the "
        "filter gains g. We measure an interaction matrix B once for each value of Q:")
    r.eq("B[m, k] = (response of band k at the centre of band m) / G_p,   G_p = 12 dB prototype gain")
    r.p("The diagonal of B is exactly 1, and B[m, k] for neighbouring bands is the “leak” into the next "
        "band. For the slider values t the corrected gains are computed as")
    r.eq("g₀ = B⁻¹t,    g_{i+1} = g_i + B⁻¹ (t − r(g_i))")
    r.p("where r(g) is the exact response of the cascade at the band centres. The first step is the "
        "linear (matrix) solution; the refinement steps correct the remaining error, which comes from the fact "
        "that a bell's shape changes slightly with its gain. This is a Newton-like iteration with a fixed "
        "approximate Jacobian B and costs one 10 × 10 matrix-vector product per step. It stops when every "
        "centre is within 0.01 dB (at most 6 steps). Two safeguards were added: the filter gains are limited to "
        "±24 dB, and the best candidate seen so far (including the uncorrected gains) is returned, so the "
        "correction can never make the response worse. The correction is computed only when a slider moves.")

    r.h2("Linear-phase FIR reference")
    r.p("For the comparison, the same target response is realized as a linear-phase FIR filter (offline only). "
        "The target curve joins the slider values with straight lines on a logarithmic frequency axis. The "
        "filter is designed with the window method (`scipy.signal.firwin2`, Hamming window) for odd lengths "
        "L = 1025 and L = 4097. The symmetric impulse response gives exactly linear phase and a constant group "
        "delay of (L − 1)/2 samples. Processing uses FFT convolution with overlap-add.")

    r.h2("Output stage and limiter")
    r.p("The output stage applies a smoothed output gain and a peak limiter with a ceiling c = −1 dBFS "
        "(0.891):")
    r.eq("env[n] = max(|x[n]|, r·env[n−1]),   y[n] = x[n]·min(1, c / env[n])")
    r.p("The attack is instantaneous: without look-ahead this is the only way to guarantee |y| ≤ c. The "
        "release is slow (time constant 100 ms, r = exp(−1/(f_s·0.1))) so that the gain does not follow "
        "every waveform peak. The recursion is unrolled into a running maximum of decayed peaks and computed with "
        "`numpy.maximum.accumulate` in the logarithmic domain, so no per-sample Python loop is needed.")

    r.h2("Audio effects")
    r.p("**Echo** is a feedback delay line on a circular buffer (maximum 2000 ms):")
    r.eq("d[n] = x[n−D] + fb·d[n−D],   y[n] = x[n] + mix·d[n]")
    r.p("**Chorus and flanger** read the input with a delay that is moved by an LFO, "
        "D[n] = delay + depth·(1 + sinφ[n])/2, where the phase φ is advanced sample by sample "
        "from zero after `reset()` (no clock, no randomness). The fractional delay is read with linear "
        "interpolation. The chorus uses 10–40 ms without feedback; the flanger uses 0.5–10 ms with "
        "feedback (−0.9 … 0.9). The right channel's LFO is shifted by 90° for stereo width.")
    r.p("**Schroeder reverb** uses four parallel feedback comb filters followed by two series all-pass filters "
        "(gain 0.7). The comb gains are computed from the reverberation time:")
    r.eq("g = 10^(−3d / (f_s·RT60))")
    r.p("so that the tail decays by 60 dB in RT60 seconds. A first-order low-pass filter in each comb's "
        "feedback loop (damping) makes high frequencies decay faster. The right channel uses delays that are 23 "
        "samples longer, which decorrelates the two tails.")
    r.p("**Distortion** applies soft clipping y = tanh(g·x) with g = 10^(drive/20), followed by a "
        "first-order low-pass tone filter, a dry/wet mix and an output level.")
    r.p("The feedback effects need the value written at time n − D to compute time n. To avoid a per-sample "
        "Python loop, each block is processed in chunks of at most D_min − 1 samples: inside such a chunk "
        "every read position lies before the chunk, so the whole chunk is computed with NumPy at once. When the "
        "delay is longer than the block, the block is a single chunk.")

    r.h2("Real-time engine and user interface")
    r.p("The `AudioEngine` reads the music file into memory before playback (or opens the microphone input) "
        "and starts a sounddevice stream. The callback only cuts the next block, calls `chain.process`, measures "
        "the time with `time.perf_counter` and counts underruns reported by PortAudio. Two quantities describe "
        "the real-time behaviour:")
    r.eq("RTF = processing time of a block / (N / f_s),    latency = device latency + N / f_s")
    r.p("RTF < 1 means that the system keeps up; the target was a mean RTF below 0.3. The GUI (tkinter and "
        "matplotlib) builds the effect panels automatically from `param_specs()` and only talks to the chain "
        "through `set_param`, so it never touches the DSP code.")

    r.h2("Plan of work and evaluation")
    r.table(["Step", "Task", "Responsible"], [
        ["1", "Interface contract, shared core, contract tests, processing chain, offline tool", "Both"],
        ["2", "IIR graphic equalizer (biquad cascade), tested offline block by block", "Person 1"],
        ["3", "Band interaction correction and linear-phase FIR comparison", "Person 1"],
        ["4", "Echo, chorus and flanger with circular buffers", "Person 2"],
        ["5", "Schroeder reverb and distortion", "Person 2"],
        ["6", "Output stage with limiter, EQ accuracy analysis", "Person 1"],
        ["7", "Real-time audio engine, graphical user interface and presets, latency and CPU load "
              "measurement", "Person 2"],
        ["8", "Integration, end-to-end checks, Windows application", "Person 1"],
        ["9", "Listening tests, report, presentation", "Both"],
    ], "Project steps.", widths=[1.2, 10.4, 3.0], size=9.5, center=False)
    r.p("The evaluation uses the following measurements, all produced by one command "
        "(`python -m analysis.run_all`):")
    r.bullets([
        "equalizer accuracy: maximum and mean error (dB) between the slider values and the actual response at "
        "the band centres, and against the target curve over 31.25 Hz – 16 kHz, with and without correction;",
        "IIR versus FIR: magnitude error, group delay, filter order, operations per sample and processing time;",
        "effects: impulse responses, spectrograms of music before and after each effect, and the RT60 of the "
        "reverb measured from the impulse response with Schroeder backward integration (T30 method);",
        "real time: latency, mean and maximum RTF and underruns for block sizes 128, 256, 512 and 1024;",
        "an end-to-end check of the offline tool: with the “Flat” preset the output must equal the "
        "input as long as the limiter is not active;",
        "automated tests (pytest) for the contract and for each module.",
    ])


def results_equalizer(r: Report) -> None:
    rows = read_csv("eq_correction.csv")
    by = {(x["setting"], x["correction"]): x for x in rows}
    names = {"single_band": "Single band +12 dB (1 kHz)", "bass_boost": "Bass boost (31–125 Hz +12 dB)",
             "alternating": "Alternating ±12 dB", "rock": "Preset “Rock”",
             "vocal": "Preset “Vocal”", "random": "Random settings"}
    table = []
    for key, label in names.items():
        off, on = by[(key, "0")], by[(key, "1")]
        table.append([label, f"{num(off['centre_max_db'])} / {num(off['centre_mean_db'])}",
                      f"{num(on['centre_max_db'], 3)} / {num(on['centre_mean_db'], 3)}",
                      f"{num(on['range_max_db'])} / {num(on['range_mean_db'])}"])
    r.h2("Graphic equalizer accuracy")
    r.p("Table 3 shows the error of the IIR equalizer for six settings. Without correction, the neighbouring "
        "bands add to each other: a single band at +12 dB already raises the neighbouring band centres by 2.5 dB, "
        "and in the alternating ±12 dB setting the peaks reach only about ±8 dB (Figure 3). With the "
        "correction the error at the band centres is below 0.01 dB in every case.")
    r.table(["Setting", "No correction: max / mean (dB)", "Correction: max / mean (dB)",
             "Correction, whole range: max / mean (dB)"], table,
            "Equalizer error at the band centres (slider values) and over 31.25 Hz – 16 kHz.",
            widths=[4.3, 3.4, 3.4, 3.5])
    r.figure(FIGURES / "eq_response_alternating.png",
             "Alternating ±12 dB setting: target (slider values), IIR response without and with band "
             "interaction correction.")
    r.figure(FIGURES / "eq_correction_errors.png",
             "Maximum error at the band centres for the six test settings, without and with correction.")
    r.p("Between the band centres the cascade is still a sum of bell curves, so the deviation from the "
        "straight-line target remains 0.6–3.0 dB after correction, the largest for the alternating setting. "
        "The 16 kHz band is compressed towards the Nyquist frequency (22.05 kHz) because of the bilinear "
        "transform: the response must return to 0 dB at Nyquist. For very wide bands (Q = 0.5) some targets "
        "cannot be reached at all; here the safeguards keep the gains bounded and the error never grows. The "
        "correction takes about 0.15–0.2 ms per slider change and runs only once per change.")


def results_fir(r: Report) -> None:
    rows = [x for x in read_csv("eq_comparison.csv") if x["setting"] in ("rock", "alternating")]
    by = {(x["setting"], x["method"]): x for x in rows}
    table = []
    for method in ("IIR (no correction)", "IIR (correction)", "FIR 1025", "FIR 4097"):
        rock, alt = by[("rock", method)], by[("alternating", method)]
        table.append([method, rock["order"], rock["mults_per_sample"],
                      f"{num(rock['centre_max_db'], 3)} / {num(alt['centre_max_db'], 2)}",
                      f"{num(rock['group_delay_median_ms'])} / {num(rock['group_delay_max_ms'])}",
                      f"{float(rock['time_per_block_us']):.0f}"])
    r.h2("IIR versus linear-phase FIR")
    r.table(["Method", "Order", "Mult. per sample", "Max error at centres (dB): Rock / ±12",
             "Group delay (ms): median / max (Rock)", "Time per 512 block (µs)"], table,
            "Comparison of the IIR equalizer and linear-phase FIR filters of length 1025 and 4097.",
            widths=[3.2, 1.4, 1.8, 3.0, 3.0, 2.2], size=9)
    r.figure(FIGURES / "eq_iir_vs_fir_alternating.png",
             "Alternating ±12 dB setting: corrected IIR equalizer and FIR filters of length 1025 and 4097.")
    r.figure(FIGURES / "eq_group_delay.png", "Group delay of the corrected IIR equalizer and of the FIR filters "
                                             "(“Rock” preset).")
    r.p("The frequency resolution of a FIR filter is roughly f_s/L, about 43 Hz for L = 1025. The short FIR "
        "therefore cannot separate the 31, 63 and 125 Hz bands (error up to 16 dB in the alternating setting); "
        "the 4097-tap filter is much better in the bass and follows the target between the band centres more "
        "closely than the IIR cascade. But every frequency is delayed by (L − 1)/2 samples: 11.6 ms for "
        "L = 1025 and 46.4 ms for L = 4097, on top of the block latency. The group delay of the IIR equalizer is "
        "close to zero at most frequencies (median below 0.1 ms) and grows only around boosted bass bands, "
        "where one period is already tens of milliseconds long. In direct form the IIR needs 50 multiplications "
        "per sample against 4097 for the long FIR; with FFT convolution the measured time difference is smaller "
        "(about 4×). The corrected IIR cascade is therefore the right choice for real time, while the "
        "linear-phase FIR is a useful offline reference.")


def results_effects(r: Report) -> None:
    r.h2("Audio effects")
    r.p("All five effects pass the contract tests, including block equivalence. Effect-specific tests check that "
        "the echo repeats exactly at the delay with amplitudes mix, mix·fb, mix·fb², … "
        "(Figure 7), that the flanger creates comb notches deeper than 15 dB in a noise spectrum, that the LFO "
        "restarts after a reset, that the two reverb channels are decorrelated and that the distortion output "
        "never exceeds the output level.")
    r.figure(FIGURES / "effects_ir_echo.png", "Impulse response of the echo (350 ms, feedback 0.35, mix 0.3).")
    rt = read_csv("reverb_rt60.csv")
    table = []
    for x in rt:
        if x["damping"] in ("0.0", "0.3"):
            table.append([num(x["rt60_set_s"], 1), num(x["damping"], 1),
                          f"{num(x['rt60_left_s'])} / {num(x['rt60_right_s'])}", num(x["error_pct"], 1)])
    r.p("The reverberation time was measured from the impulse response with Schroeder backward integration: a "
        "line is fitted to the energy decay curve between −5 and −35 dB and extended to −60 dB. "
        "Without damping the measured RT60 equals the set value within 1 % (Table 5, Figure 8). With damping, high "
        "frequencies decay faster and the broadband RT60 is 13–22 % shorter, which is the intended effect "
        "and within the ±25 % tolerance of the tests.")
    r.table(["RT60 set (s)", "Damping", "Measured left / right (s)", "Error (%)"], table,
            "Set and measured reverberation time.", widths=[3.0, 2.4, 5.0, 2.6])
    r.figure(FIGURES / "effects_reverb_edc.png", "Energy decay curves of the reverb for five RT60 settings "
                                                 "(damping 0).")
    r.figure(FIGURES / "effects_distortion_curve.png",
             "Distortion: tanh transfer curves for several drive values compared with hard clipping (left) and a "
             "220 Hz sine before and after the effect (right).")
    r.figure(FIGURES / "effects_spectrogram_flanger.png",
             "Spectrogram of a music excerpt before and after the flanger: the moving comb notches are visible.")
    timing = read_csv("effects_timing.csv")
    r.table(["Effect", "Median (ms)", "Mean (ms)", "Max (ms)", "Mean RTF"],
            [[x["effect"].capitalize(), num(x["median_ms"], 3), num(x["mean_ms"], 3), num(x["max_ms"], 2),
              num(x["rtf_mean"], 3)] for x in timing],
            "Processing time of one 512-sample stereo block (11.6 ms of audio) at the default settings "
            "(development environment).",
            widths=[3.0, 2.6, 2.6, 2.6, 2.6])
    r.p("Every effect needs well below 1 ms per block on average (the design goal was 2 ms), thanks to the "
        "vectorized chunk processing of the feedback delay lines.")


def results_realtime(r: Report) -> None:
    lat = read_csv("latency.csv")
    device = not lat[0]["mode"].startswith("offline")
    rows = []
    for x in lat:
        dev = (num(x["device_latency_ms"], 1), False) if device else (TODO, True)
        tot = (num(x["total_latency_ms"], 1), False) if device else (TODO, True)
        und = (str(int(float(x["underruns"]))), False) if device else (TODO, True)
        rows.append([x["block_size"], num(x["block_ms"], 1), num(x["rtf_mean"], 3), num(x["rtf_max"], 2),
                     dev, tot, und])
    r.h2("Real-time performance")
    where = ("on the presentation computer's sound card" if device else
             "in the development environment (a Linux cloud container without a sound card, CPU load only)")
    r.p(f"Table 7 shows the latency and the real-time factor for four block sizes with every module of the "
        f"chain switched on, measured {where}.")
    r.table(["Block size", "N/f_s (ms)", "Mean RTF", "Max RTF", "Device latency (ms)", "Total latency (ms)",
             "Underruns"], rows, "Latency and real-time factor versus block size, all modules on.",
            widths=[1.8, 1.8, 1.8, 1.8, 2.5, 2.5, 2.0], size=9)
    if not device:
        r.p("[To be completed on the presentation computer: `python -m analysis.run_all --file audio/test.wav "
            "--device`, then run this report script again; the table and Figure 11 are filled in automatically.]",
            highlight=True)
    r.figure(FIGURES / "latency_vs_blocksize.png", "Latency and CPU load versus block size.")
    r.p(realtime_discussion(lat))


def latency_summary(lat: list[dict]) -> dict:
    """Facts for the text, taken from results/latency.csv."""
    device = not lat[0]["mode"].startswith("offline")
    blocks = [int(x["block_size"]) for x in lat]
    rtf_max = {int(x["block_size"]): float(x["rtf_max"]) for x in lat}
    rtf_mean = [float(x["rtf_mean"]) for x in lat]
    under = {int(x["block_size"]): int(float(x["underruns"])) for x in lat} if device else {}
    total = {int(x["block_size"]): float(x["total_latency_ms"]) for x in lat} if device else {}
    safe = [b for b in blocks if rtf_max[b] < 0.5 and under.get(b, 0) == 0]
    return {"device": device, "blocks": blocks, "rtf_max": rtf_max, "rtf_mean": rtf_mean, "under": under,
            "total": total, "over_one": [b for b in blocks if rtf_max[b] > 1.0],
            "with_underruns": [b for b in blocks if under.get(b, 0) > 0],
            "recommended": safe[0] if safe else blocks[-1]}


def join_blocks(blocks: list[int]) -> str:
    return ", ".join(f"N = {b}" for b in blocks)


def realtime_discussion(lat: list[dict]) -> str:
    f = latency_summary(lat)
    blocks = f["blocks"]
    block_ms = {int(x["block_size"]): float(x["block_ms"]) for x in lat}
    worst = max(blocks, key=lambda b: f["rtf_max"][b])
    text = (f"The block buffer N/f_s grows linearly with the block size, from {block_ms[blocks[0]]:.1f} ms to "
            f"{block_ms[blocks[-1]]:.1f} ms. ")
    if f["device"]:
        dev = [float(x["device_latency_ms"]) for x in lat]
        tot = list(f["total"].values())
        if min(dev) > 2 * block_ms[blocks[-1]]:
            text += (f"On this computer, however, the device latency reported by the audio driver was "
                     f"{min(dev):.0f}\u2013{max(dev):.0f} ms for every block size, so the driver's own buffers, "
                     f"not the block size, set the total latency ({min(tot):.0f}\u2013{max(tot):.0f} ms). The default "
                     "Windows driver interface (MME) uses large buffers; a low-latency interface such as WASAPI or "
                     "ASIO would be needed to benefit from small blocks. ")
        else:
            text += (f"Together with the device latency ({min(dev):.1f}\u2013{max(dev):.1f} ms) the total latency "
                     f"grows from {f['total'][blocks[0]]:.1f} ms at N = {blocks[0]} to "
                     f"{f['total'][blocks[-1]]:.1f} ms at N = {blocks[-1]}. ")
    meets = [b for b, m in zip(blocks, f["rtf_mean"]) if m < 0.3]
    text += (f"The mean RTF stays between {min(f['rtf_mean']):.2f} and {max(f['rtf_mean']):.2f}, below 1 for "
             "every block size; it is higher for small blocks because every block has a fixed Python call "
             "overhead. "
             + (f"The design target of a mean RTF below 0.3 is met for {join_blocks(meets)}. " if meets else
                "The design target of a mean RTF below 0.3 is not met. ")
             + "The maximum RTF is the critical value: a short hiccup of the operating system or of Python (for "
               "example garbage collection) uses a large part of a short block. ")
    if f["over_one"]:
        text += (f"For {join_blocks(f['over_one'])} single blocks exceeded RTF = 1 "
                 f"(highest {f['rtf_max'][worst]:.2f})"
                 + (", but no underrun occurred because the large device buffer absorbed these delays. "
                    if f["device"] and not f["with_underruns"] else ", which can cause an underrun. "))
    else:
        text += f"No block exceeded RTF = 1 (highest value {f['rtf_max'][worst]:.2f} at N = {worst}). "
    if f["device"]:
        if f["with_underruns"]:
            text += ("Underruns were counted for " + ", ".join(
                f"N = {b} ({f['under'][b]})" for b in f["with_underruns"]) + ". ")
        elif not f["over_one"]:
            text += "No underrun occurred at any block size during the 20 s measurements. "
        text += (f"On the presentation computer we therefore use N = {f['recommended']} (total latency "
                 f"{f['total'][f['recommended']]:.1f} ms), the smallest block size whose maximum RTF stayed below "
                 "0.5 without underruns.")
    else:
        text += ("The timing values depend strongly on the computer; on a shared cloud machine they vary from run "
                 "to run. We therefore recommend N = 512 for playback from files and N = 256 for live input.")
    return text


LISTENING_CSV = HERE / "listening_tests.csv"


def listening_rows() -> list[list[str]]:
    """Rows of docs/report/listening_tests.csv (comma or semicolon separated, as Excel saves it)."""
    if not LISTENING_CSV.exists():
        return []
    raw = LISTENING_CSV.read_bytes()
    for encoding in ("utf-8-sig", "cp1254"):            # Excel on a Turkish Windows may save cp1254
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) < 2:
        return []
    delimiter = ";" if lines[0].count(";") > lines[0].count(",") else ","
    rows = list(csv.reader(lines[1:], delimiter=delimiter))
    return [(row + [""] * 4)[:4] for row in rows if any(cell.strip() for cell in row)]


def results_check_gui(r: Report) -> None:
    rows = [x for x in read_csv("offline_check.csv") if x["preset"] == "Flat"]
    r.h2("End-to-end check of the offline tool")
    r.p("The offline tool (`offline.py`) processes a file block by block exactly as in real time. Test tracks "
        "were processed with the presets Flat, Rock and Concert Hall (Table 8).")
    r.table(["Track", "Input peak (dBFS)", "Output peak (dBFS)", "Max difference", "Flat = input"],
            [[x["track"], num(x["input_peak_dbfs"], 1), num(x["output_peak_dbfs"], 1),
              num(x["max_diff_to_input"], 4), "yes" if x["flat_equals_input"] == "True" else
              "no (limiter active)"] for x in rows],
            "“Flat” preset: output compared with the input.", widths=[4.6, 2.4, 2.4, 2.4, 2.8])
    r.p("For normal levels the Flat output equals the input sample for sample. For a track that reaches 0 dBFS "
        "the limiter reduces the peaks to −1 dBFS, as designed.")
    if rows and rows[0]["track"].startswith("synthetic"):
        r.p("[The tracks above are synthetic test signals; run `python -m analysis.offline_check` with the "
            "three test songs in audio/ to replace them.]", highlight=True)

    r.h2("User interface")
    r.figure(HERE / "gui_screenshot.png",
             "Graphical user interface while playing a test track with the “Rock” preset, echo and "
             "reverb switched on. (Captured on a virtual display with a dummy audio device, so the RTF values in "
             "the status bar are not representative.)")
    r.bullets([
        "**Equalizer panel:** 10 vertical sliders, Q slider, correction and on/off check boxes, and the total "
        "response curve (`GraphicEQ.frequency_response`), updated while a slider moves.",
        "**Effect panels:** built automatically from `chain.param_specs()` (label, unit, range, default), with an "
        "on/off switch per effect; a new parameter appears without changing the GUI code.",
        "**Output panel:** output gain, limiter switch and a peak meter in dBFS.",
        "**Transport:** file or microphone, play/stop, block size (can be changed while playing), 8 presets, "
        "and an A/B switch that bypasses the whole chain to hear the original sound.",
        "**Live spectrum** of the output (about 20 frames per second, drawn with matplotlib blitting) and a "
        "**status bar** with RTF, underruns and latency.",
    ])
    r.p("The GUI was tested automatically on a virtual display while audio was playing: all presets, switching "
        "every module on and off, all block sizes, A/B and 300 random slider moves, without errors or stream "
        "interruptions.")

    r.h2("Windows application")
    r.p("The program was also packaged as a Windows application (`RT-EQ.exe`) with PyInstaller, so that it runs "
        "by double-clicking, without a Python installation. A GitHub Actions workflow builds it on a Windows "
        "machine after every change, runs the tests and a self-test of the packaged program (libraries, audio "
        "DLLs, presets, processing chain and GUI) and provides the application as a download.")


def problems(r: Report) -> None:
    r.h2("Problems faced and solutions")
    r.bullets([
        "**Band interaction.** The cascade response deviated by up to 5 dB from the sliders. Solved with the "
        "interaction-matrix correction (≤ 0.005 dB). For Q = 0.5 the first version of the iteration "
        "diverged; limiting the gains to ±24 dB and keeping the best candidate fixed it.",
        "**Feedback loops in Python.** Echo, flanger, reverb and limiter are recursive, and per-sample Python "
        "loops would be too slow. The delay lines are processed in chunks shorter than the delay, and the limiter "
        "envelope is computed as a running maximum, so no per-sample loop is needed (all effects below 1 ms per "
        "block).",
        "**Clicks when the echo delay changes.** Jumping to a new delay reads from a different place in the "
        "buffer (sample-to-sample step 0.46 for a test sine). Smoothing the delay over 150 ms reduced it to 0.05; "
        "the echoes only bend in pitch for a moment, like a tape echo.",
        "**Late callbacks caused by the GUI.** Python lets only one thread run Python code at a time (the GIL). "
        "With a busy second thread, 90 of 90 blocks of 512 samples missed their deadline. Setting the thread "
        "switch interval to 0.5 ms while a stream runs reduced this to 0 (1 of 4096 blocks for N = 128). The GUI "
        "spectrum is drawn with blitting to keep the GUI thread short.",
        "**Large device latency.** sounddevice uses large “high latency” device buffers by default, "
        "which hid the effect of the block size (34.8 ms at N = 128). The engine requests “low latency” "
        "(8.7 ms at N = 128 on the test device). On the presentation computer the default Windows driver "
        "still adds about 100 ms (Table 7); a WASAPI or ASIO device would be needed for lower latency.",
        "**Glide at the start of processed files.** After loading a preset, the smoothers moved from 0 dB to the "
        "preset values during the first 100 ms. The offline tool now resets the chain after loading a preset.",
        "**Missing modules in the Windows application.** The chain loads the effect modules by name, which "
        "PyInstaller cannot see; the first package contained only the equalizer. The self-test found the "
        "problem, and the module list is now taken from the chain's own table.",
        "**EQ boosts that are hard to hear on loud music.** In listening, the equalizer changes seemed weaker "
        "than expected. Modern recordings already peak near 0 dBFS, so the limiter turns the whole signal down "
        "after a boost. With a heavily compressed test signal at 0 dBFS, the “Bass Boost” preset "
        "raised the bass by only 1.3 dB while mid and treble dropped by 3.2 dB; with the output gain set to "
        "−9 dB the full +4.8 dB bass boost was preserved. Recommendation: keep the output gain around "
        "−6 to −12 dB and raise the playback volume instead.",
    ], numbered=True)
    r.h2("Listening tests")
    rows = listening_rows()
    if rows:
        r.listening_table = r.n_tab + 1
        r.p("Informal listening tests were made with the test sounds and the three test songs, as planned in the "
            f"proposal (Table {r.listening_table}).")
        r.table(["Sound / song", "Setting", "Playback device", "Observation"], rows,
                "Informal listening tests.", widths=[3.2, 3.0, 2.6, 5.8], size=9, center=False)
    else:
        r.p("[To be completed by the team: fill in docs/report/listening_tests.csv (sound or song, setting, "
            "playback device, observation, one test per line) and run this script again.]", highlight=True)


def conclusion(r: Report) -> None:
    r.label("Conclusion")
    r.p("We built a complete real-time music processor in Python: a 10-band graphic equalizer, five audio "
        "effects, an output limiter, a real-time audio engine, a graphical user interface and a Windows "
        "application. All items of the proposed methodology were implemented. The block-based processor contract "
        "with its block-equivalence test proved to be the key design decision: every module keeps its state "
        "correctly across blocks, so the same code runs offline and in real time and produces identical results.")
    r.p("The band interaction correction reduced the equalizer error at the band centres from up to 5 dB to "
        "below 0.01 dB, at a cost of about 0.2 ms per slider change. The comparison with linear-phase FIR filters "
        "confirmed the expectation from the literature: a FIR filter can follow the target curve more closely "
        "between the band centres, but it needs thousands of coefficients for the bass bands and delays the "
        "signal by 11.6–46.4 ms, while the IIR cascade has 20th order and almost no delay. The reverb "
        "reaches its set RT60 within 1 % without damping, and all effects need well below 1 ms per 512-sample "
        "block.")
    r.p("The main limitations are related to Python and to the measurement setup. The maximum processing time "
        "per block varies much more than the mean, so very small blocks (N = 128) are at risk of underruns; the "
        "GIL had to be managed carefully. Between the band centres the IIR equalizer can still deviate by a few "
        "dB for extreme settings, and on loud recordings the limiter hides part of the equalizer boost unless the "
        "output gain is lowered.")
    f = latency_summary(read_csv("latency.csv"))
    if f["device"]:
        b = f["recommended"]
        r.p(f"On the presentation computer the total latency was {f['total'][b]:.1f} ms at N = {b}, and "
            + ("no underrun occurred at any block size." if not f["with_underruns"] else
               "underruns appeared only for " + join_blocks(f["with_underruns"]) + ".")
            + (f" The results of the listening tests are listed in Table {r.listening_table}."
               if listening_rows() else ""))
    missing = ([] if f["device"] else ["the measured device latency, total latency and number of underruns"]) + \
              ([] if listening_rows() else ["the conclusion from the listening tests"])
    if missing:
        r.p("[To be completed: " + " and ".join(missing) + ".]", highlight=True)
    r.p("Possible future work: shelving filters for the lowest and highest bands or a parallel equalizer [6], a "
        "look-ahead limiter or automatic gain compensation, a measured round-trip latency with a loop-back "
        "cable, and an implementation of the audio thread in a compiled language for lower and more stable "
        "processing times.")


REFERENCES = [
    "U. Zölzer, Ed., ~DAFX: Digital Audio Effects~, 2nd ed. Chichester, UK: Wiley, 2011.",
    "J. D. Reiss and A. P. McPherson, ~Audio Effects: Theory, Implementation and Application~. Boca Raton, "
    "FL: CRC Press, 2015.",
    "A. V. Oppenheim and R. W. Schafer, ~Discrete-Time Signal Processing~, 3rd ed. Upper Saddle River, NJ: "
    "Pearson, 2010.",
    "V. Välimäki and J. D. Reiss, “All about audio equalization: Solutions and frontiers,” "
    "~Applied Sciences~, vol. 6, no. 5, p. 129, 2016.",
    "R. Bristow-Johnson, “Cookbook formulae for audio EQ biquad filter coefficients” (Audio EQ "
    "Cookbook), online document.",
    "J. Rämö, V. Välimäki, and B. Bank, “High-precision parallel graphic equalizer,” "
    "~IEEE/ACM Trans. Audio, Speech, Lang. Process.~, vol. 22, no. 12, pp. 1894–1904, 2014.",
    "M. R. Schroeder, “Natural sounding artificial reverberation,” ~J. Audio Eng. Soc.~, vol. 10, "
    "no. 3, pp. 219–223, 1962.",
    "J. Dattorro, “Effect design, Part 1: Reverberator and other filters,” ~J. Audio Eng. Soc.~, "
    "vol. 45, no. 9, pp. 660–684, 1997.",
    "V. Välimäki, J. D. Parker, L. Savioja, J. O. Smith, and J. S. Abel, “Fifty years of "
    "artificial reverberation,” ~IEEE Trans. Audio, Speech, Lang. Process.~, vol. 20, no. 5, "
    "pp. 1421–1448, 2012.",
    "W. C. Pirkle, ~Designing Audio Effect Plugins in C++~, 2nd ed. New York, NY: Routledge, 2019.",
    "V. Välimäki and J. Liski, “Accurate cascade graphic equalizer,” ~IEEE Signal "
    "Processing Letters~, vol. 24, no. 2, pp. 176–180, 2017.",
    "Jezar at Dreampoint, “Freeverb,” public-domain reverberator source code, 2000.",
    "C. R. Harris et al., “Array programming with NumPy,” ~Nature~, vol. 585, pp. 357–362, 2020.",
    "P. Virtanen et al., “SciPy 1.0: Fundamental algorithms for scientific computing in Python,” "
    "~Nature Methods~, vol. 17, pp. 261–272, 2020.",
    "J. D. Hunter, “Matplotlib: A 2D graphics environment,” ~Computing in Science & Engineering~, "
    "vol. 9, no. 3, pp. 90–95, 2007.",
    "M. Geier, “python-sounddevice,” https://python-sounddevice.readthedocs.io; PortAudio, "
    "http://www.portaudio.com.",
    "PyInstaller Development Team, “PyInstaller,” https://pyinstaller.org.",
    "Anthropic, “Claude Code,” AI coding assistant, https://claude.com/claude-code.",
]


def references_and_code(r: Report) -> None:
    r.h2("References")
    for i, ref in enumerate(REFERENCES, 1):
        par = r.par("BodyText")
        par.paragraph_format.left_indent = Cm(0.9)
        par.paragraph_format.first_line_indent = Cm(-0.9)
        par.paragraph_format.space_after = Pt(3)
        r._runs(par, f"[{i}] {ref}", size=11)

    r.h2("Code")
    r.p("The complete source code is included as a separate file (`rt-eq-effects-code.zip`, a copy of the "
        "GitHub repository AriifBurhan/rt-eq-effects). Main parts:")
    r.table(["Folder / file", "Contents"], [
        ["dsp/", "Shared core (common.py), graphic equalizer (eq.py), FIR equalizer (eq_fir.py), output stage "
                 "(output.py), processing chain (chain.py), effects (effects/)"],
        ["realtime/engine.py", "Real-time audio engine (sounddevice / PortAudio)"],
        ["gui/app.py, main.py", "Graphical user interface"],
        ["offline.py", "File-to-file processing in blocks"],
        ["analysis/", "Scripts that produce every figure and table of this report (run_all.py)"],
        ["tests/", "234 automated tests (pytest), including the contract tests for every module"],
        ["packaging/", "Windows application (PyInstaller) and self-test"],
    ], "Structure of the source code.", widths=[4.0, 10.6], center=False)
    r.p("Running: `pip install -r requirements.txt`, then `python main.py` (GUI), `pytest -q` (tests) and "
        "`python -m analysis.run_all` (figures and tables).")


def main() -> None:
    r = Report(TEMPLATE)
    front_matter(r)
    problem_statement(r)
    introduction(r)
    methodology(r)
    r.h1("Implementation and Simulation Results")
    r.h2("Implementation details")
    r.p("The project is written in Python (tested with versions 3.12 and 3.13) and consists of about 25 source "
        "modules. Every module follows the processor contract of the Methodology section and is covered by "
        "the automated test suite (234 tests). Three tools support the work: `offline.py` processes a file "
        "block by block exactly as in real time, `python -m analysis.run_all` produces all figures and tables, "
        "and `python main.py` starts the user interface. The results below were produced with these tools; "
        "unless noted otherwise, synthetic test signals were used.")
    results_equalizer(r)
    results_fir(r)
    results_effects(r)
    results_realtime(r)
    results_check_gui(r)
    problems(r)
    conclusion(r)
    references_and_code(r)
    r.save(OUTPUT)
    print("saved", OUTPUT)


if __name__ == "__main__":
    main()
