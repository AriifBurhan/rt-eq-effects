@echo off
rem Run every measurement on THIS computer's sound card and rebuild the report.
rem Before: put the three test songs (WAV, FLAC or MP3) into the audio folder.
rem Double-click this file, or run it from cmd in the project folder.
cd /d "%~dp0"

where python >nul 2>nul || (
    echo Python was not found. Install Python 3.11 or newer from python.org
    echo and tick "Add python.exe to PATH" during the installation.
    goto :error
)

if not exist .venv\Scripts\python.exe (
    echo [1/5] Creating the virtual environment...
    python -m venv .venv || goto :error
)
echo [1/5] Installing the packages...
.venv\Scripts\python -m pip install -q -r requirements.txt python-docx || goto :error

set "MUSIC="
for %%f in (audio\*.wav audio\*.flac audio\*.mp3) do if not defined MUSIC set "MUSIC=%%f"
if not defined MUSIC (
    echo No song found. Put your three test songs ^(WAV, FLAC or MP3^) into the audio folder.
    goto :error
)
echo Using "%MUSIC%" for the spectrograms and the latency measurement.

echo [2/5] Running the tests...
.venv\Scripts\python -m pytest -q || goto :error

echo [3/5] Measuring on the sound card. This takes about 2 minutes:
echo       keep the volume low and do not use the computer meanwhile.
.venv\Scripts\python -m analysis.run_all --file "%MUSIC%" --device || goto :error

echo [4/5] Building the report...
.venv\Scripts\python docs\report\diagrams.py >nul || goto :error
.venv\Scripts\python docs\report\make_report.py || goto :error

echo [5/5] Done. Results: results\latency.csv, results\offline_check.csv
echo       Report: docs\report\Project_Report.docx
start "" "docs\report\Project_Report.docx"
pause
exit /b 0

:error
echo.
echo Stopped because of the error above.
pause
exit /b 1
