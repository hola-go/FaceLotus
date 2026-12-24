@echo off
title FaceLotus - Installer
cd /d "%~dp0"

echo ==================================================
echo   FaceLotus - Automatic Setup and Asset Installer
echo ==================================================
echo.

set "PY_CMD=python"
python --version >nul 2>&1
if errorlevel 1 (
    py -3.11 --version >nul 2>&1
    if not errorlevel 1 (
        set "PY_CMD=py -3.11"
    ) else (
        py --version >nul 2>&1
        if not errorlevel 1 (
            set "PY_CMD=py"
        ) else (
            echo [ERROR] Python 3.11 not found! Install it and check "Add python.exe to PATH".
            pause
            exit /b 1
        )
    )
)

%PY_CMD% --version
echo.
echo Select installation mode:
echo   1 - Search Only              (~6-7 GB: features, models_trained, dataset, .venv)
echo   2 - Search + Training        (~8-9 GB: + base models siglip2-base and dinov3-vitb16)
echo   3 - Search + Training + Qwen (~9-11 GB: all components)
echo   4 - Update dataset and models_trained only (fast sync from HuggingFace)
echo.
choice /c 1234 /n /m "Enter 1-4: "
if errorlevel 4 goto :fast_update
if errorlevel 3 set "INSTALL_MODE=train_qwen" & goto :hw_select
if errorlevel 2 set "INSTALL_MODE=train" & goto :hw_select
set "INSTALL_MODE=search"
goto :hw_select

:fast_update
if exist ".venv\Scripts\python.exe" (
    echo.
    echo [FAST SYNC] Updating features, models_trained and dataset/bodys.bin...
    ".venv\Scripts\python.exe" -B scripts\install_assets.py --mode update
    pause
    exit /b %errorlevel%
)
set "INSTALL_MODE=update"

:hw_select
echo.
echo Select PyTorch / Hardware mode:
echo   1 - NVIDIA GPU (torch 2.6.0 + CUDA 12.4)
echo   2 - New NVIDIA RTX 50xx (latest torch + CUDA 12.8)
echo   3 - CPU only
echo.
choice /c 123 /n /m "Enter 1, 2 or 3: "

if errorlevel 3 set "HW_MODE=cpu" & set "TORCH_CMD=torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu" & goto :venv_step
if errorlevel 2 set "HW_MODE=cu128" & set "TORCH_CMD=torch torchvision --index-url https://download.pytorch.org/whl/cu128" & goto :venv_step
set "HW_MODE=cu124"
set "TORCH_CMD=torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124"

:venv_step
if not exist ".venv\Scripts\python.exe" (
    echo.
    echo [1/4] Creating .venv...
    %PY_CMD% -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create .venv
        pause
        exit /b 1
    )
) else (
    echo.
    echo [1/4] Reusing existing .venv...
)

echo [2/4] Installing PyTorch and dependencies...
".venv\Scripts\python.exe" -m pip install --upgrade pip --no-cache-dir
".venv\Scripts\python.exe" -m pip install %TORCH_CMD% --no-cache-dir --progress-bar on
if errorlevel 1 (
    echo [ERROR] PyTorch install failed.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m pip install transformers==5.24.1 huggingface_hub==2.5.0 safetensors==0.8.0 numpy==2.3.2 opencv-python==5.1.0.95 pillow==13.0.0 tqdm==4.70.1 --no-cache-dir --progress-bar on
if errorlevel 1 (
    echo [ERROR] Dependencies install failed.
    pause
    exit /b 1
)

echo.
echo [3/4] Creating required folders and downloading assets (%INSTALL_MODE%, %HW_MODE%)...
".venv\Scripts\python.exe" -B scripts\install_assets.py --mode %INSTALL_MODE% --hw %HW_MODE%
if errorlevel 1 (
    echo [ERROR] Asset installation failed.
    pause
    exit /b 1
)

echo.
echo [4/4] Verification:
".venv\Scripts\python.exe" -c "import torch, transformers, cv2, PIL; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| Transformers:', transformers.__version__)"
echo.
echo [OK] FaceLotus is ready! Launch run_WebUI.bat or run.bat
pause
