# 🚀 Quick Start Guide - Sign Language Recognition
# Hướng Dẫn Nhanh - Nhận Diện Ngôn Ngữ Ký Hiệu

## 📦 Cài Đặt Nhanh / Quick Installation

### Option 1: Automatic Setup (Recommended)

#### Linux/Mac:
```bash
chmod +x setup.sh
./setup.sh
```

#### Windows:
```batch
setup.bat
```

### Option 2: Manual Setup

```bash
# 1. Tạo virtual environment
python -m venv venv

# 2. Kích hoạt virtual environment
# Linux/Mac:
source venv/bin/activate
# Windows:
venv\Scripts\activate

# 3. Cài đặt dependencies
pip install -r requirements.txt

# 4. Huấn luyện model demo
python train_sign_language.py
```

## 🎯 Sử Dụng Cơ Bản / Basic Usage

### 1. Real-time Recognition (Webcam)

```bash
python sign_language_recognition.py
```

**Điều khiển:**
- Giơ tay trước camera để nhận diện
- Nhấn `q` để thoát

### 2. Train với Dữ Liệu Riêng

```bash
python train_sign_language.py
```

Chọn:
- `1`: Train với synthetic data (test nhanh)
- `2`: Thu thập data từ webcam
- `3`: Train với image dataset

### 3. Jupyter Notebook Demo

```bash
jupyter notebook sign_language_demo.ipynb
```

### 4. Sử Dụng Trong Code

```python
from sign_language_recognition import SignLanguageRecognizer

# Tạo recognizer
recognizer = SignLanguageRecognizer(model_path='sign_language_model.h5')

# Real-time webcam
recognizer.run_webcam()

# Hoặc xử lý ảnh
import cv2
image = cv2.imread('test.jpg')
frame, sign, conf, emotion, emo_conf = recognizer.process_frame(image)
print(f"Detected: {sign} ({conf:.2f})")
```

## 📊 Thu Thập Dữ Liệu / Data Collection

### Cách 1: Từ Webcam
```python
from train_sign_language import SignLanguageDataCollector

collector = SignLanguageDataCollector()
samples = collector.collect_data_from_webcam('A', num_samples=100)
```

### Cách 2: Từ Dataset Có Sẵn
```bash
# Tạo cấu trúc thư mục
python download_datasets.py
# Chọn option 3

# Thêm ảnh vào:
# data/custom/A/img1.jpg
# data/custom/A/img2.jpg
# data/custom/B/img1.jpg
# ...
```

### Cách 3: Download Kaggle Datasets
```bash
# Cài đặt Kaggle API trước
pip install kaggle

# Download
python download_datasets.py
# Chọn option 1 hoặc 2
```

## 🎓 Training Models

### Model Cơ Bản
```python
from sign_language_recognition import SignLanguageRecognizer
from tensorflow.keras.utils import to_categorical
import numpy as np

# Load data
X_train = np.load('data/X_train.npy')
y_train = np.load('data/y_train.npy')
y_train = to_categorical(y_train, 26)

# Train
recognizer = SignLanguageRecognizer()
history = recognizer.train(X_train, y_train, epochs=50)

# Save
recognizer.save_model('my_model.h5')
```

### Model Nâng Cao (với LSTM)
```python
from tensorflow import keras
from tensorflow.keras import layers

# Custom architecture
model = keras.Sequential([
    layers.Input(shape=(None, 63)),  # Sequence input
    layers.LSTM(128, return_sequences=True),
    layers.Dropout(0.3),
    layers.LSTM(64),
    layers.Dropout(0.3),
    layers.Dense(26, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
```

## 🔍 Testing & Evaluation

### Test với Webcam
```bash
python sign_language_recognition.py
```

### Test với Ảnh
```python
from example_usage import example_2_process_image
example_2_process_image()
```

### Batch Evaluation
```python
from example_usage import example_6_model_evaluation
example_6_model_evaluation()
```

## 📱 Export cho Mobile

### TensorFlow Lite
```python
import tensorflow as tf

# Load model
model = tf.keras.models.load_model('sign_language_model.h5')

# Convert to TFLite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

# Save
with open('sign_language_model.tflite', 'wb') as f:
    f.write(tflite_model)
```

### ONNX
```bash
pip install tf2onnx
python -m tf2onnx.convert --keras sign_language_model.h5 --output model.onnx
```

## 🛠️ Troubleshooting

### Webcam không hoạt động
```python
# Thử camera index khác
import cv2
cap = cv2.VideoCapture(1)  # Thử 0, 1, 2...
```

### MediaPipe lỗi detection
```python
# Giảm confidence threshold
hands = mp_hands.Hands(
    min_detection_confidence=0.3,  # Giảm từ 0.5
    min_tracking_confidence=0.3
)
```

### Out of Memory
```python
# Giảm batch size
model.fit(X, y, batch_size=16)  # Thay vì 32

# Hoặc dùng generator
from tensorflow.keras.preprocessing.image import ImageDataGenerator
datagen = ImageDataGenerator()
model.fit(datagen.flow(X, y, batch_size=16))
```

### Import Error
```bash
# Reinstall packages
pip uninstall tensorflow opencv-python mediapipe
pip install tensorflow opencv-python mediapipe
```

## 📚 Tài Nguyên / Resources

### Datasets
- [ASL Alphabet (Kaggle)](https://www.kaggle.com/grassknoted/asl-alphabet)
- [Sign Language MNIST](https://www.kaggle.com/datamunge/sign-language-mnist)
- [Google Sign Language](https://github.com/google/sign-language-recognition)

### Documentation
- [MediaPipe Hands](https://google.github.io/mediapipe/solutions/hands)
- [TensorFlow Guide](https://www.tensorflow.org/guide)
- [OpenCV Tutorials](https://docs.opencv.org/master/d9/df8/tutorial_root.html)

### Papers
- [Sign Language Recognition Survey](https://paperswithcode.com/task/sign-language-recognition)
- [MediaPipe Paper](https://arxiv.org/abs/2006.10214)

## 🎯 Next Steps

1. **Cải thiện Model:**
   - Thu thập thêm data
   - Thử architectures khác
   - Data augmentation

2. **Thêm Features:**
   - Dynamic gestures (từ, câu)
   - Multi-hand recognition
   - Translation to text/speech

3. **Deploy:**
   - Web app với Flask/FastAPI
   - Mobile app (React Native/Flutter)
   - Edge device (Raspberry Pi)

## 💡 Tips

### Tăng Accuracy:
1. **Data Quality:**
   - Đa dạng ánh sáng, góc độ
   - Nhiều người khác nhau
   - 100+ samples/class

2. **Model Architecture:**
   - Thêm layers hoặc units
   - Thử LSTM cho sequences
   - Ensemble models

3. **Training:**
   - Data augmentation
   - Learning rate scheduling
   - Early stopping

### Real-time Performance:
1. **Optimization:**
   - Model quantization
   - TensorRT optimization
   - Batch processing

2. **Smoothing:**
   - Moving average predictions
   - Kalman filtering
   - Temporal consistency

## 🆘 Help

Gặp vấn đề? / Need help?
- Mở issue trên GitHub
- Xem documentation
- Check examples trong `example_usage.py`

---

**Happy Coding! 🚀**
