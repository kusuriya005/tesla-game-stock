# 📁 Project Structure - Sign Language Recognition
# Cấu Trúc Dự Án - Nhận Diện Ngôn Ngữ Ký Hiệu

## 📋 Overview / Tổng Quan

Dự án AI nhận diện ngôn ngữ ký hiệu (A-Z) với khả năng phát hiện cảm xúc, sử dụng MediaPipe và TensorFlow.

AI project for sign language recognition (A-Z) with emotion detection, using MediaPipe and TensorFlow.

## 🗂️ File Structure / Cấu Trúc Thư Mục

```
sign-language-recognition/
│
├── 📄 Core Python Files
│   ├── sign_language_recognition.py    # Main model class
│   ├── train_sign_language.py          # Training scripts
│   ├── example_usage.py                # Usage examples
│   └── download_datasets.py            # Dataset downloader
│
├── 📓 Documentation
│   ├── README.md                       # Main documentation
│   ├── QUICK_START.md                  # Quick start guide
│   └── PROJECT_STRUCTURE.md            # This file
│
├── 🔧 Setup Files
│   ├── requirements.txt                # Python dependencies
│   ├── setup.sh                        # Linux/Mac setup script
│   └── setup.bat                       # Windows setup script
│
├── 📊 Notebooks
│   └── sign_language_demo.ipynb        # Interactive demo
│
├── 📁 Data Directories (created on setup)
│   ├── data/
│   │   ├── custom/                     # Custom dataset (A-Z folders)
│   │   ├── samples/                    # Sample images
│   │   ├── asl_alphabet/              # ASL Alphabet dataset
│   │   └── sign_mnist/                # Sign Language MNIST
│   │
│   └── models/                        # Saved models
│       ├── sign_language_model.h5
│       ├── sign_language_model.tflite
│       └── saved_model/
│
└── 🔍 Generated Files (auto-created)
    ├── __pycache__/                   # Python cache
    ├── venv/                          # Virtual environment
    └── confusion_matrix.png           # Evaluation output
```

## 📄 File Descriptions / Mô Tả Các File

### Core Files

#### 1. `sign_language_recognition.py`
**Main Model Class - Lớp Mô Hình Chính**

```python
SignLanguageRecognizer:
  ├── __init__()                    # Initialize MediaPipe & model
  ├── create_model()                # Create neural network
  ├── extract_hand_landmarks()      # Extract hand features
  ├── extract_face_landmarks()      # Extract face features
  ├── predict_sign()                # Predict sign language
  ├── estimate_emotion()            # Estimate emotion
  ├── process_frame()               # Process single frame
  ├── run_webcam()                  # Real-time recognition
  ├── train()                       # Train model
  ├── save_model()                  # Save trained model
  └── load_model()                  # Load saved model
```

**Key Features:**
- MediaPipe integration for hand/face tracking
- Deep neural network (Dense layers)
- Real-time webcam processing
- Emotion detection from face landmarks

#### 2. `train_sign_language.py`
**Training Pipeline - Pipeline Huấn Luyện**

```python
SignLanguageDataCollector:
  ├── extract_landmarks_from_image()    # Extract from static image
  ├── collect_data_from_webcam()        # Collect via webcam
  └── prepare_dataset_from_folder()     # Load from folder

Training Functions:
  ├── train_model_with_synthetic_data() # Demo training
  ├── train_model_from_webcam()         # Webcam data training
  └── train_model_from_dataset()        # Dataset training
```

**Features:**
- Multiple data collection methods
- Synthetic data generation for testing
- Webcam-based data collection
- Image dataset processing

#### 3. `example_usage.py`
**Usage Examples - Các Ví Dụ Sử Dụng**

7 comprehensive examples:
1. Basic webcam recognition
2. Static image processing
3. Custom training
4. Video file processing
5. Batch prediction
6. Model evaluation
7. Real-time with filters

#### 4. `download_datasets.py`
**Dataset Management - Quản Lý Dataset**

Functions:
- Download ASL Alphabet (Kaggle)
- Download Sign Language MNIST
- Setup dataset structure
- Kaggle API configuration

### Documentation Files

#### 1. `README.md`
Main project documentation in Vietnamese & English:
- Project overview
- Features
- Installation guide
- Usage instructions
- Model architecture
- Tips & tricks
- Resources

#### 2. `QUICK_START.md`
Quick start guide:
- Installation steps
- Basic usage
- Data collection
- Training
- Deployment

#### 3. `PROJECT_STRUCTURE.md` (this file)
Project architecture and file descriptions

### Setup Files

#### 1. `requirements.txt`
Python dependencies:
```
tensorflow>=2.13.0
opencv-python>=4.8.0
mediapipe>=0.10.3
scikit-learn>=1.3.0
matplotlib>=3.7.2
jupyter>=1.0.0
```

#### 2. `setup.sh` / `setup.bat`
Automated setup scripts:
- Create virtual environment
- Install dependencies
- Create directories
- Train initial model

### Notebooks

#### 1. `sign_language_demo.ipynb`
Interactive Jupyter notebook:
- Library installation
- Model training demo
- Visualization
- Testing examples
- Model export
- Tips and guidelines

## 🔄 Data Flow / Luồng Dữ Liệu

```
Input (Webcam/Image)
        ↓
MediaPipe Processing
        ↓
Hand Landmarks (21 points × 3 coords = 63 features)
Face Landmarks (for emotion)
        ↓
Neural Network
        ↓
Output:
  - Sign Prediction (A-Z)
  - Confidence Score
  - Emotion Detection
```

## 🧠 Model Architecture / Kiến Trúc Mô Hình

```
Input Layer: 63 features
    ↓
Dense(128) + ReLU + Dropout(0.3)
    ↓
Dense(64) + ReLU + Dropout(0.3)
    ↓
Dense(32) + ReLU
    ↓
Dense(26) + Softmax
    ↓
Output: A-Z probabilities
```

**Parameters:**
- Input: 63 (21 hand landmarks × 3)
- Output: 26 (A-Z alphabet)
- Activation: ReLU + Softmax
- Optimizer: Adam
- Loss: Categorical Crossentropy

## 🚀 Workflow / Quy Trình Làm Việc

### 1. Development Workflow
```
1. Setup Environment
   ↓
2. Collect/Download Data
   ↓
3. Train Model
   ↓
4. Evaluate Performance
   ↓
5. Fine-tune
   ↓
6. Deploy
```

### 2. Training Workflow
```
Data Collection
   ├── Webcam → collect_data_from_webcam()
   ├── Images → prepare_dataset_from_folder()
   └── Synthetic → generate_synthetic_data()
        ↓
Data Preprocessing
   ├── Extract landmarks
   ├── Normalize
   └── Augment
        ↓
Model Training
   ├── Split train/val
   ├── Train epochs
   └── Validate
        ↓
Evaluation
   ├── Test accuracy
   ├── Confusion matrix
   └── Classification report
        ↓
Export Model
   ├── .h5 (Keras)
   ├── .tflite (Mobile)
   └── SavedModel (Serving)
```

### 3. Inference Workflow
```
Input Frame
   ↓
MediaPipe Hand Detection
   ↓
Extract 21 Landmarks
   ↓
Normalize Coordinates
   ↓
Neural Network Prediction
   ↓
Argmax → Sign Letter
   ↓
Display Result
```

## 📊 Directory Details / Chi Tiết Thư Mục

### `data/custom/`
Custom dataset structure:
```
data/custom/
├── A/
│   ├── img_001.jpg
│   ├── img_002.jpg
│   └── ...
├── B/
│   ├── img_001.jpg
│   └── ...
└── ... (Z)
```

### `models/`
Saved models:
```
models/
├── sign_language_model.h5           # Keras format
├── sign_language_model.tflite       # TensorFlow Lite
├── saved_model/                     # SavedModel format
│   ├── assets/
│   ├── variables/
│   └── saved_model.pb
└── checkpoints/                     # Training checkpoints
```

## 🔌 Dependencies / Các Phụ Thuộc

### Core Dependencies
- **TensorFlow 2.13+**: Deep learning framework
- **OpenCV**: Computer vision
- **MediaPipe**: Hand/face tracking
- **NumPy**: Numerical operations
- **scikit-learn**: ML utilities

### Optional Dependencies
- **Jupyter**: Interactive notebooks
- **Matplotlib/Seaborn**: Visualization
- **Kaggle**: Dataset downloads
- **Pandas**: Data handling

## 🎯 Usage Patterns / Mẫu Sử Dụng

### Pattern 1: Quick Demo
```bash
./setup.sh
python sign_language_recognition.py
```

### Pattern 2: Custom Training
```bash
python train_sign_language.py  # Option 2
python sign_language_recognition.py
```

### Pattern 3: Research/Development
```bash
jupyter notebook sign_language_demo.ipynb
```

### Pattern 4: Production
```python
from sign_language_recognition import SignLanguageRecognizer
recognizer = SignLanguageRecognizer('models/production_model.h5')
# Use in your app
```

## 🔧 Customization / Tùy Chỉnh

### Add New Features
1. Edit `sign_language_recognition.py`
2. Add methods to `SignLanguageRecognizer` class
3. Update examples in `example_usage.py`

### Modify Model
1. Edit `create_model()` in `sign_language_recognition.py`
2. Adjust layers, units, or architecture
3. Retrain with `train_sign_language.py`

### Add Datasets
1. Use `download_datasets.py` to add download functions
2. Create data loading in `train_sign_language.py`
3. Update documentation

## 📈 Performance / Hiệu Năng

### Metrics Tracked
- Training/Validation Accuracy
- Loss curves
- Confusion Matrix
- Per-class accuracy
- Inference time

### Optimization
- Model quantization (TFLite)
- Batch processing
- GPU acceleration
- Multi-threading

## 🛠️ Maintenance / Bảo Trì

### Regular Tasks
1. Update dependencies: `pip install -U -r requirements.txt`
2. Collect more data: Improve accuracy
3. Retrain periodically: Adapt to new patterns
4. Monitor performance: Track metrics

### Version Control
- Use git for code versioning
- Tag releases: v1.0, v1.1, etc.
- Document changes in CHANGELOG

## 📚 Learning Resources / Tài Liệu Học Tập

Within this project:
1. **README.md**: Complete documentation
2. **QUICK_START.md**: Beginner guide
3. **sign_language_demo.ipynb**: Interactive tutorial
4. **example_usage.py**: Code examples

External:
1. MediaPipe docs
2. TensorFlow tutorials
3. Computer Vision courses
4. Sign language datasets

## 🤝 Contributing / Đóng Góp

To contribute:
1. Fork repository
2. Create feature branch
3. Add/modify files following structure
4. Update documentation
5. Submit pull request

## 📝 License / Giấy Phép

MIT License - See LICENSE file

---

**Project maintained by: [Your Name]**
**Last updated: 2025-10-16**
