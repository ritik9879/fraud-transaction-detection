@echo off
setlocal
cd /d "%~dp0"

echo ==================================================
echo  Fraud Transaction Detection - Local Setup and Run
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

if not exist ".venv\.deps_installed" (
    echo [2/3] Installing required packages...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    if errorlevel 1 (
        echo [ERROR] Failed to upgrade pip.
        pause
        exit /b 1
    )

    ".venv\Scripts\python.exe" -m pip install pandas numpy scikit-learn imbalanced-learn xgboost joblib matplotlib seaborn notebook
    if errorlevel 1 (
        echo [ERROR] Failed to install dependencies.
        pause
        exit /b 1
    )

    echo installed> ".venv\.deps_installed"
) else (
    echo [2/3] Dependencies already installed ^(delete .venv\.deps_installed to reinstall^).
)

if not exist "creditcard.csv" (
    echo.
    echo [NOTE] creditcard.csv was not found in this folder.
    echo        Download it from: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
    echo        and place creditcard.csv in this folder.
    echo.
)

echo [3/3] Launching Jupyter Notebook...
".venv\Scripts\python.exe" -m notebook "fraud-transaction-detection.ipynb" %*
if errorlevel 1 (
    echo.
    echo [ERROR] Jupyter Notebook exited with an error.
    pause
    exit /b 1
)

endlocal
