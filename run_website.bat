@echo off
setlocal
cd /d "%~dp0"

echo ==================================================
echo  Fraud Transaction Detection - Website Launcher
echo ==================================================
echo.

where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python was not found in PATH.
    echo Please install Python 3.10+ and ensure "Add Python to PATH" is checked.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating virtual environment in .venv...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
) else (
    echo [1/3] Existing virtual environment found in .venv.
)

".venv\Scripts\python.exe" -c "import flask" >nul 2>&1
if errorlevel 1 (
    echo [2/3] Installing required packages...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    if errorlevel 1 (
        echo [ERROR] Failed to upgrade pip.
        pause
        exit /b 1
    )
    ".venv\Scripts\python.exe" -m pip install flask pandas numpy scikit-learn imbalanced-learn xgboost joblib matplotlib seaborn notebook
    if errorlevel 1 (
        echo [ERROR] Failed to install dependencies.
        pause
        exit /b 1
    )
) else (
    echo [2/3] All required packages are installed.
)

echo [3/3] Starting web dashboard at http://127.0.0.1:5000 ...
echo       Press Ctrl+C in this window to stop the server.
echo.
".venv\Scripts\python.exe" "app.py" --open %*
if errorlevel 1 (
    echo.
    echo [ERROR] Website exited with an error.
    pause
    exit /b 1
)

endlocal
