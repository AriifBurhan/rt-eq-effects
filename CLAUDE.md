# CLAUDE.md

This is a two-person student project: a real-time graphic equalizer and audio effects processor in Python.

## Always
- Read `README.md` before writing any code. It is the binding contract (audio format, the `Processor` interface, parameter names and units, file ownership, tests).
- Only create or edit the files owned by the person you are working with (README section 1). If a shared file (`dsp/common.py`, `README.md`, `CLAUDE.md`, `tests/signals.py`, `analysis/plot_style.py`) seems to need a change, stop and tell the user instead of editing it.
- Blocks are `numpy` arrays of shape `(N, C)`, `float32`, range −1…1, `FS = 44100`. Code must work for any block length N ≥ 1.
- `_process` runs on the audio thread: no printing, file I/O, sleeping or locks; do not modify the input in place; vectorize where possible.
- `on_param_change` runs on the GUI thread: only update smoother targets or set a dirty flag.
- Every processor must pass `tests/test_contract.py`, including the block-equivalence test. Add new processor classes to `ALL_PROCESSORS` in `tests/conftest.py`.
- Run `pytest -q` before saying a task is done, and report the result.
- Keep code readable for students: short functions, docstrings, comments that explain the DSP (equations, why a choice was made).

## Communication
- The user writes in Turkish; answer in Turkish. Code, identifiers, comments and commit messages are in English.
- When you finish a task, explain briefly what you built and how it works, so the user can present it.
