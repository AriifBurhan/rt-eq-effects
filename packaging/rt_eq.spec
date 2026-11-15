# PyInstaller recipe for the Windows application.
#
#   python -m PyInstaller --noconfirm --clean packaging/rt_eq.spec
#
# Result: dist/RT-EQ/RT-EQ.exe (+ an _internal folder with Python and the libraries).
# "onedir" (a folder) instead of "onefile": it starts in about a second, while a
# single .exe would unpack ~200 MB to a temporary folder at every start.
import sys
from pathlib import Path

ROOT = Path(SPECPATH).resolve().parent          # SPECPATH = folder of this file
sys.path.insert(0, str(ROOT))
from dsp.chain import MODULE_CLASSES            # noqa: E402  (needs ROOT on sys.path)

# dsp/chain.py loads the effect modules by name (importlib), which PyInstaller
# cannot see. Take the list from the chain itself so it always stays in sync.
CHAIN_MODULES = sorted({module for module, _ in MODULE_CLASSES.values()})

a = Analysis(
    [str(ROOT / "packaging" / "launcher.py")],
    pathex=[str(ROOT)],                         # so dsp, gui, realtime, offline are found
    datas=[(str(ROOT / "presets" / "presets.json"), "presets")],
    hiddenimports=CHAIN_MODULES,
    excludes=["pytest", "tests", "IPython", "PyQt5", "PyQt6", "PySide2", "PySide6", "wx"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="RT-EQ",
    console=False,                              # no black console window
    icon=str(ROOT / "packaging" / "icon.ico"),
)
coll = COLLECT(exe, a.binaries, a.datas, name="RT-EQ")
