"""
Training Script for Sign Language Recognition Model
Script Huấn Luyện Mô Hình Nhận Diện Ngôn Ngữ Ký Hiệu
"""

import cv2
import numpy as np
import os
import pickle
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from sign_language_recognition import SignLanguageRecognizer
import mediapipe as mp

class SignLanguageDataCollector:
    """Collect and prepare training data for sign language"""
    
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=True,
            max_num_hands=1,
            min_detection_confidence=0.5
        )
        
    def extract_landmarks_from_image(self, image_path):
        """Extract hand landmarks from image"""
        image = cv2.imread(image_path)
        if image is None:
            return None
        
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.hands.process(image_rgb)
        
        if results.multi_hand_landmarks:
            landmarks = []
            for landmark in results.multi_hand_landmarks[0].landmark:
                landmarks.extend([landmark.x, landmark.y, landmark.z])
            return landmarks
        
        return None
    
    def collect_data_from_webcam(self, label, num_samples=100):
        """Collect training data from webcam"""
        cap = cv2.VideoCapture(0)
        collected_samples = []
        count = 0
        
        print(f"\nCollecting data for sign '{label}'")
        print(f"Press SPACE to capture ({num_samples} samples needed)")
        print("Press 'q' to finish early")
        
        while count < num_samples:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Extract landmarks
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(frame_rgb)
            
            # Display frame
            display_frame = frame.copy()
            cv2.putText(
                display_frame,
                f"Sign: {label} | Collected: {count}/{num_samples}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )
            
            if results.multi_hand_landmarks:
                # Draw landmarks
                mp.solutions.drawing_utils.draw_landmarks(
                    display_frame,
                    results.multi_hand_landmarks[0],
                    self.mp_hands.HAND_CONNECTIONS
                )
            
            cv2.imshow('Data Collection', display_frame)
            
            key = cv2.waitKey(1) & 0xFF
            
            # Capture sample on SPACE
            if key == ord(' ') and results.multi_hand_landmarks:
                landmarks = []
                for landmark in results.multi_hand_landmarks[0].landmark:
                    landmarks.extend([landmark.x, landmark.y, landmark.z])
                
                if len(landmarks) == 63:
                    collected_samples.append(landmarks)
                    count += 1
                    print(f"Captured sample {count}/{num_samples}")
            
            # Quit early
            elif key == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        
        return collected_samples
    
    def prepare_dataset_from_folder(self, data_folder):
        """Prepare dataset from folder structure: data_folder/A/, data_folder/B/, etc."""
        X = []
        y = []
        
        for label in os.listdir(data_folder):
            label_path = os.path.join(data_folder, label)
            if not os.path.isdir(label_path):
                continue
            
            print(f"Processing {label}...")
            
            for image_file in os.listdir(label_path):
                image_path = os.path.join(label_path, image_file)
                landmarks = self.extract_landmarks_from_image(image_path)
                
                if landmarks:
                    X.append(landmarks)
                    y.append(ord(label) - ord('A'))  # Convert A-Z to 0-25
        
        return np.array(X), np.array(y)


def train_model_with_synthetic_data():
    """Train model with synthetic/demo data for testing"""
    print("Creating synthetic training data...")
    
    # Create synthetic data (26 classes A-Z, 100 samples each)
    num_classes = 26
    samples_per_class = 100
    
    X_train = []
    y_train = []
    
    for class_idx in range(num_classes):
        for _ in range(samples_per_class):
            # Generate synthetic hand landmarks
            # Each class has slightly different patterns
            landmarks = np.random.randn(63) * 0.1 + class_idx * 0.05
            X_train.append(landmarks)
            y_train.append(class_idx)
    
    X_train = np.array(X_train)
    y_train = np.array(y_train)
    
    # Convert labels to categorical
    y_train_cat = to_categorical(y_train, num_classes)
    
    # Split data
    X_train_split, X_val, y_train_split, y_val = train_test_split(
        X_train, y_train_cat, test_size=0.2, random_state=42
    )
    
    print(f"Training samples: {len(X_train_split)}")
    print(f"Validation samples: {len(X_val)}")
    
    # Create and train model
    recognizer = SignLanguageRecognizer()
    
    print("\nTraining model...")
    history = recognizer.train(X_train_split, y_train_split, epochs=30, batch_size=32)
    
    # Evaluate
    print("\nEvaluating model...")
    loss, accuracy = recognizer.model.evaluate(X_val, y_val, verbose=0)
    print(f"Validation Accuracy: {accuracy*100:.2f}%")
    
    # Save model
    recognizer.save_model('sign_language_model.h5')
    
    return recognizer, history


def train_model_from_webcam():
    """Train model by collecting data from webcam"""
    collector = SignLanguageDataCollector()
    
    X_train = []
    y_train = []
    
    # Collect data for A-Z (you can modify this)
    signs_to_collect = ['A', 'B', 'C', 'D', 'E']  # Example: collect 5 signs
    
    for sign in signs_to_collect:
        samples = collector.collect_data_from_webcam(sign, num_samples=50)
        
        for sample in samples:
            X_train.append(sample)
            y_train.append(ord(sign) - ord('A'))
    
    X_train = np.array(X_train)
    y_train = to_categorical(y_train, 26)
    
    # Train model
    recognizer = SignLanguageRecognizer()
    history = recognizer.train(X_train, y_train, epochs=50)
    recognizer.save_model('sign_language_model_webcam.h5')
    
    return recognizer


def train_model_from_dataset(data_folder):
    """Train model from image dataset"""
    collector = SignLanguageDataCollector()
    
    print("Loading dataset from folder...")
    X, y = collector.prepare_dataset_from_folder(data_folder)
    
    if len(X) == 0:
        print("No data found! Please check your dataset folder.")
        return None
    
    print(f"Total samples: {len(X)}")
    
    # Convert to categorical
    y_cat = to_categorical(y, 26)
    
    # Split data
    X_train, X_val, y_train, y_val = train_test_split(
        X, y_cat, test_size=0.2, random_state=42
    )
    
    # Train
    recognizer = SignLanguageRecognizer()
    history = recognizer.train(X_train, y_train, epochs=50)
    
    # Evaluate
    loss, accuracy = recognizer.model.evaluate(X_val, y_val)
    print(f"Validation Accuracy: {accuracy*100:.2f}%")
    
    recognizer.save_model('sign_language_model_dataset.h5')
    
    return recognizer


if __name__ == "__main__":
    import sys
    
    print("=" * 50)
    print("Sign Language Recognition - Training")
    print("=" * 50)
    print("\nTraining Options:")
    print("1. Train with synthetic data (for testing)")
    print("2. Train with webcam data collection")
    print("3. Train with image dataset (provide folder path)")
    
    choice = input("\nEnter your choice (1/2/3): ")
    
    if choice == '1':
        train_model_with_synthetic_data()
    elif choice == '2':
        train_model_from_webcam()
    elif choice == '3':
        data_folder = input("Enter dataset folder path: ")
        if os.path.exists(data_folder):
            train_model_from_dataset(data_folder)
        else:
            print("Folder not found!")
    else:
        print("Invalid choice!")
