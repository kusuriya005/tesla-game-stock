#!/bin/bash

# Sign Language Recognition - Setup Script
# Script Cài Đặt Nhận Diện Ngôn Ngữ Ký Hiệu

echo "======================================================"
echo "Sign Language Recognition - Setup"
echo "Nhận Diện Ngôn Ngữ Ký Hiệu - Cài Đặt"
echo "======================================================"

# Check Python version
echo -e "\n1. Checking Python version..."
python3 --version

if [ $? -ne 0 ]; then
    echo "Error: Python 3 is not installed!"
    exit 1
fi

# Create virtual environment
echo -e "\n2. Creating virtual environment..."
python3 -m venv venv

# Activate virtual environment
echo -e "\n3. Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo -e "\n4. Upgrading pip..."
pip install --upgrade pip

# Install requirements
echo -e "\n5. Installing requirements..."
pip install -r requirements.txt

# Create data directories
echo -e "\n6. Creating data directories..."
mkdir -p data/custom
mkdir -p data/samples
mkdir -p models

# Download test model (create synthetic one)
echo -e "\n7. Creating initial model..."
python3 -c "
from train_sign_language import train_model_with_synthetic_data
print('Training initial model with synthetic data...')
train_model_with_synthetic_data()
"

echo -e "\n======================================================"
echo "Setup completed successfully!"
echo "Cài đặt hoàn tất!"
echo "======================================================"

echo -e "\nNext steps:"
echo "1. Activate virtual environment: source venv/bin/activate"
echo "2. Run demo: python sign_language_recognition.py"
echo "3. Or open Jupyter: jupyter notebook sign_language_demo.ipynb"
echo -e "\nBước tiếp theo:"
echo "1. Kích hoạt môi trường ảo: source venv/bin/activate"
echo "2. Chạy demo: python sign_language_recognition.py"
echo "3. Hoặc mở Jupyter: jupyter notebook sign_language_demo.ipynb"
