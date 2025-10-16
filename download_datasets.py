"""
Helper Script to Download Sign Language Datasets
Script Tải Các Dataset Ngôn Ngữ Ký Hiệu
"""

import os
import urllib.request
import zipfile
import kaggle
from pathlib import Path

def download_asl_alphabet():
    """Download ASL Alphabet dataset from Kaggle"""
    print("Downloading ASL Alphabet Dataset from Kaggle...")
    print("Note: Bạn cần cài đặt Kaggle API và setup credentials")
    print("Hướng dẫn: https://github.com/Kaggle/kaggle-api")
    
    # Create data directory
    data_dir = Path('data/asl_alphabet')
    data_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        # Download using Kaggle API
        os.system('kaggle datasets download -d grassknoted/asl-alphabet -p data/asl_alphabet')
        
        # Unzip
        zip_path = 'data/asl_alphabet/asl-alphabet.zip'
        if os.path.exists(zip_path):
            print("Extracting files...")
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall('data/asl_alphabet')
            os.remove(zip_path)
            print("Dataset downloaded successfully!")
        else:
            print("Download failed. Please check Kaggle API setup.")
    except Exception as e:
        print(f"Error: {e}")
        print("\nManual download instructions:")
        print("1. Visit: https://www.kaggle.com/grassknoted/asl-alphabet")
        print("2. Download the dataset")
        print("3. Extract to: data/asl_alphabet/")


def download_sign_mnist():
    """Download Sign Language MNIST dataset"""
    print("Downloading Sign Language MNIST Dataset...")
    
    data_dir = Path('data/sign_mnist')
    data_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        os.system('kaggle datasets download -d datamunge/sign-language-mnist -p data/sign_mnist')
        
        zip_path = 'data/sign_mnist/sign-language-mnist.zip'
        if os.path.exists(zip_path):
            print("Extracting files...")
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall('data/sign_mnist')
            os.remove(zip_path)
            print("Dataset downloaded successfully!")
        else:
            print("Download failed.")
    except Exception as e:
        print(f"Error: {e}")
        print("\nManual download instructions:")
        print("1. Visit: https://www.kaggle.com/datamunge/sign-language-mnist")
        print("2. Download the dataset")
        print("3. Extract to: data/sign_mnist/")


def download_sample_images():
    """Download sample sign language images for testing"""
    print("Downloading sample images...")
    
    data_dir = Path('data/samples')
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # Sample image URLs (you can add more)
    sample_urls = [
        # Add public URLs to sample sign language images here
    ]
    
    print("Note: Add your own sample images to data/samples/")
    print("Or use the webcam data collection feature!")


def prepare_dataset_structure():
    """Create proper dataset directory structure"""
    print("Creating dataset directory structure...")
    
    # Create directories for A-Z
    for letter in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ':
        dir_path = Path(f'data/custom/{letter}')
        dir_path.mkdir(parents=True, exist_ok=True)
    
    print("Directory structure created at: data/custom/")
    print("Add your images to the respective letter folders!")
    
    # Create README
    readme_content = """# Custom Sign Language Dataset

## Structure
Each letter folder should contain images of that sign:

```
data/custom/
├── A/
│   ├── img_001.jpg
│   ├── img_002.jpg
│   └── ...
├── B/
│   ├── img_001.jpg
│   └── ...
└── ...
```

## Guidelines for Images
1. Clear hand gesture visible
2. Good lighting
3. Neutral background preferred
4. Various angles and distances
5. Multiple people if possible

## Recommended:
- At least 100 images per letter
- Mix of different:
  - People
  - Lighting conditions
  - Backgrounds
  - Hand positions
"""
    
    with open('data/custom/README.md', 'w', encoding='utf-8') as f:
        f.write(readme_content)
    
    print("README created at: data/custom/README.md")


def setup_kaggle_api():
    """Setup instructions for Kaggle API"""
    print("\n" + "="*60)
    print("KAGGLE API SETUP INSTRUCTIONS")
    print("HƯỚNG DẪN CÀI ĐẶT KAGGLE API")
    print("="*60)
    
    print("\n1. Install Kaggle:")
    print("   pip install kaggle")
    
    print("\n2. Get API credentials:")
    print("   - Go to: https://www.kaggle.com/account")
    print("   - Click 'Create New API Token'")
    print("   - Download kaggle.json")
    
    print("\n3. Setup credentials:")
    print("   Linux/Mac:")
    print("   mkdir -p ~/.kaggle")
    print("   mv ~/Downloads/kaggle.json ~/.kaggle/")
    print("   chmod 600 ~/.kaggle/kaggle.json")
    
    print("\n   Windows:")
    print("   mkdir C:\\Users\\<username>\\.kaggle")
    print("   move C:\\Users\\<username>\\Downloads\\kaggle.json C:\\Users\\<username>\\.kaggle\\")
    
    print("\n4. Verify installation:")
    print("   kaggle datasets list")
    
    print("\n" + "="*60)


def main():
    """Main menu"""
    print("\n" + "="*60)
    print("SIGN LANGUAGE DATASET DOWNLOADER")
    print("TẢI DATASET NGÔN NGỮ KÝ HIỆU")
    print("="*60)
    
    print("\nOptions:")
    print("1. Download ASL Alphabet Dataset (Kaggle)")
    print("2. Download Sign Language MNIST (Kaggle)")
    print("3. Prepare Custom Dataset Structure")
    print("4. Kaggle API Setup Instructions")
    print("0. Exit")
    
    choice = input("\nEnter choice: ")
    
    if choice == '1':
        download_asl_alphabet()
    elif choice == '2':
        download_sign_mnist()
    elif choice == '3':
        prepare_dataset_structure()
    elif choice == '4':
        setup_kaggle_api()
    elif choice == '0':
        print("Goodbye!")
    else:
        print("Invalid choice!")


if __name__ == "__main__":
    main()
