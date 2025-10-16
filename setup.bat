@echo off
REM Sign Language Recognition - Setup Script for Windows
REM Script Cài Đặt Nhận Diện Ngôn Ngữ Ký Hiệu cho Windows

echo ======================================================
echo Sign Language Recognition - Setup
echo Nhận Diện Ngôn Ngữ Ký Hiệu - Cài Đặt
echo ======================================================

REM Check Python version
echo.
echo 1. Checking Python version...
python --version

if %errorlevel% neq 0 (
    echo Error: Python is not installed!
    pause
    exit /b 1
)

REM Create virtual environment
echo.
echo 2. Creating virtual environment...
python -m venv venv

REM Activate virtual environment
echo.
echo 3. Activating virtual environment...
call venv\Scripts\activate.bat

REM Upgrade pip
echo.
echo 4. Upgrading pip...
python -m pip install --upgrade pip

REM Install requirements
echo.
echo 5. Installing requirements...
pip install -r requirements.txt

REM Create data directories
echo.
echo 6. Creating data directories...
mkdir data\custom 2>nul
mkdir data\samples 2>nul
mkdir models 2>nul

REM Download test model
echo.
echo 7. Creating initial model...
python -c "from train_sign_language import train_model_with_synthetic_data; train_model_with_synthetic_data()"

echo.
echo ======================================================
echo Setup completed successfully!
echo Cài đặt hoàn tất!
echo ======================================================

echo.
echo Next steps:
echo 1. Activate virtual environment: venv\Scripts\activate.bat
echo 2. Run demo: python sign_language_recognition.py
echo 3. Or open Jupyter: jupyter notebook sign_language_demo.ipynb
echo.
echo Bước tiếp theo:
echo 1. Kích hoạt môi trường ảo: venv\Scripts\activate.bat
echo 2. Chạy demo: python sign_language_recognition.py
echo 3. Hoặc mở Jupyter: jupyter notebook sign_language_demo.ipynb

pause
