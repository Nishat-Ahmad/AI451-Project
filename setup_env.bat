@echo off
echo =========================================================
echo Setting up NLP LoRA Environment
echo =========================================================

REM Check if CV venv exists and has PyTorch with CUDA
IF EXIST "..\CV\venv\Scripts\python.exe" (
    echo Found existing CUDA PyTorch venv in ..\CV\venv
    echo Installing missing NLP packages into existing venv...
    "..\CV\venv\Scripts\python.exe" -m pip install -r requirements.txt
    echo Setup complete! You can run scripts using:
    echo ..\CV\venv\Scripts\python.exe scripts\train.py
) ELSE (
    echo Creating fresh venv in NLP\.venv...
    python -m venv .venv
    call .venv\Scripts\activate
    pip install --upgrade pip
    pip install torch --index-url https://download.pytorch.org/whl/cu121
    pip install -r requirements.txt
    echo Setup complete! Activate via: .venv\Scripts\activate
)
pause
