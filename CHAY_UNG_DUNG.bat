@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion
cd /d "%~dp0"

echo ============================================================================
echo   BADMINTON COURT ANALYTICS STUDIO  ^|  100%% FULL CPU (^>= 24 FPS)
echo ============================================================================
echo.

set "VENV_PY=%~dp0.venv\Scripts\python.exe"

REM 1. Kiem tra moi truong .venv cuc bo co hoat dong tren may nay khong
if exist "%VENV_PY%" (
    "%VENV_PY%" -c "import torch, torchvision, cv2, customtkinter, PIL, scipy, matplotlib, pandas, yt_dlp" >nul 2>&1
    if !errorlevel! equ 0 (
        echo [OK] Moi truong Python da san sang. Dang mo ung dung...
        "%VENV_PY%" "%~dp0app.py"
        if !errorlevel! neq 0 (
            echo.
            echo [LOI] Ung dung ket thuc voi ma loi !errorlevel!.
            pause
        )
        exit /b 0
    ) else (
        echo [!] Thu muc .venv cu khong tuong thich voi may nay ^(do copy tu may khac^).
        echo     He thong se tu dong tao lai moi truong sach cho may ban...
        rmdir /s /q "%~dp0.venv" >nul 2>&1
    )
)

REM 2. Tim Python 3 da cai tren may
set "SYS_PY="
where py >nul 2>&1
if %errorlevel% equ 0 (
    py -3 -c "import sys; assert sys.version_info >= (3, 10)" >nul 2>&1
    if !errorlevel! equ 0 set "SYS_PY=py -3"
)
if not defined SYS_PY (
    where python >nul 2>&1
    if !errorlevel! equ 0 (
        python -c "import sys; assert sys.version_info >= (3, 10)" >nul 2>&1
        if !errorlevel! equ 0 set "SYS_PY=python"
    )
)

if not defined SYS_PY (
    echo [LOI] May ban chua cai Python 3.10 tro len ^(hoac chua them vao PATH^)!
    echo.
    echo Huong dan nhanh:
    echo   1. Tai Python 3.11 hoac 3.12 tai: https://www.python.org/downloads/
    echo   2. Khi cai dat, NHO TICH O "Add python.exe to PATH" o phia duoi cung!
    echo   3. Cai xong thi nhap dup lai file CHAY_UNG_DUNG.bat nay.
    echo.
    pause
    exit /b 1
)

echo [1/3] Lan dau chay tren may moi - Dang tao moi truong .venv...
%SYS_PY% -m venv "%~dp0.venv"
if !errorlevel! neq 0 (
    echo [LOI] Khong the tao moi truong .venv.
    pause
    exit /b 1
)

echo [2/3] Dang cai PyTorch ban CPU nhe ^(~200 MB, chi cai 1 lan duy nhat^)...
"%VENV_PY%" -m pip install --upgrade pip >nul 2>&1
"%VENV_PY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
if !errorlevel! neq 0 (
    echo [LOI] Cai dat PyTorch CPU that bai. Hay kiem tra ket noi mang!
    pause
    exit /b 1
)

echo [3/3] Dang cai cac thu vien con lai ^(OpenCV, CustomTkinter, Matplotlib, yt-dlp^)...
"%VENV_PY%" -m pip install -r "%~dp0requirements.txt"
if !errorlevel! neq 0 (
    echo [LOI] Cai dat thu vien tu requirements.txt that bai.
    pause
    exit /b 1
)

echo.
echo [OK] Cai dat thanh cong 100%%! Dang khoi dong Badminton Court Analytics Studio...
"%VENV_PY%" "%~dp0app.py"
if !errorlevel! neq 0 (
    echo.
    echo [LOI] Ung dung gap su co khi chay. Xem thong bao loi o tren.
    pause
)
exit /b 0
