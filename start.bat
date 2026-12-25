@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Execute setup.bat first.
    pause
    exit /b 1
)
where ollama >nul 2>&1
if errorlevel 1 (
    echo Ollama was not found. Install Ollama first.
    pause
    exit /b 1
)
ollama list
if errorlevel 1 (
    echo Ollama is not running. Open the Ollama app or run ollama serve.
    pause
    exit /b 1
)
start "Lab 2 - FastAPI" cmd /c call "%~dp0start_api.bat"
timeout /t 3 /nobreak >nul
start "Lab 2 - Streamlit" cmd /c call "%~dp0start_ui.bat"
