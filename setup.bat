@echo off
setlocal
cd /d "%~dp0"
echo Creating Python 3.12 virtual environment...
if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv
    if errorlevel 1 goto fail
)
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto fail
echo.
echo Setup complete. Start Ollama and pull both models before running start.bat.
pause
exit /b 0
:fail
echo.
echo Setup failed. Check Python 3.12 and the internet connection.
pause
exit /b 1
