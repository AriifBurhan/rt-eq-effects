@echo off
rem Build RT-EQ.exe on this Windows computer (double-click or run from cmd).
rem Result: dist\RT-EQ\RT-EQ.exe
cd /d "%~dp0\.."
if not exist .venv\Scripts\python.exe (
    echo Creating the virtual environment...
    python -m venv .venv || goto :error
)
.venv\Scripts\python -m pip install -r requirements.txt pyinstaller || goto :error
.venv\Scripts\python -m PyInstaller --noconfirm --clean packaging\rt_eq.spec || goto :error
echo.
echo Self-test of the packaged application...
start /wait "" dist\RT-EQ\RT-EQ.exe --selftest "%CD%\selftest.log"
type selftest.log
echo.
echo Done: dist\RT-EQ\RT-EQ.exe
pause
exit /b 0
:error
echo.
echo Build failed, see the messages above.
pause
exit /b 1
