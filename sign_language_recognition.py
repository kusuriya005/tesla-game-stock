"""
AI Model for Sign Language Recognition with Emotion Detection
Mô hình AI Nhận Diện Ngôn Ngữ Ký Hiệu với Phát Hiện Cảm Xúc
"""

import cv2
import numpy as np
import mediapipe as mp
from tensorflow import keras
from tensorflow.keras import layers
import pickle
import os

class SignLanguageRecognizer:
    """Sign Language Recognition System using MediaPipe and Deep Learning"""
    
    def __init__(self, model_path=None):
        # Initialize MediaPipe Hands
        self.mp_hands = mp.solutions.hands
        self.mp_face = mp.solutions.face_mesh
        self.mp_drawing = mp.solutions.drawing_utils
        
        # Initialize hand tracking
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Initialize face mesh for emotion detection
        self.face_mesh = self.mp_face.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            min_detection_confidence=0.5
        )
        
        # Sign language labels (A-Z)
        self.sign_labels = [chr(i) for i in range(ord('A'), ord('Z')+1)]
        
        # Emotion labels
        self.emotion_labels = ['Neutral', 'Happy', 'Sad', 'Angry', 'Surprised']
        
        # Load or create model
        if model_path and os.path.exists(model_path):
            self.model = keras.models.load_model(model_path)
        else:
            self.model = self.create_model()
    
    def create_model(self):
        """Create neural network model for sign recognition"""
        model = keras.Sequential([
            layers.Input(shape=(63,)),  # 21 landmarks * 3 coordinates
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(32, activation='relu'),
            layers.Dense(len(self.sign_labels), activation='softmax')
        ])
        
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def extract_hand_landmarks(self, frame):
        """Extract hand landmarks from frame"""
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(frame_rgb)
        
        landmarks_list = []
        
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Extract normalized coordinates
                landmarks = []
                for landmark in hand_landmarks.landmark:
                    landmarks.extend([landmark.x, landmark.y, landmark.z])
                landmarks_list.append(landmarks)
        
        return landmarks_list, results
    
    def extract_face_landmarks(self, frame):
        """Extract face landmarks for emotion detection"""
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(frame_rgb)
        
        if results.multi_face_landmarks:
            # Simple emotion estimation based on landmark positions
            face_landmarks = results.multi_face_landmarks[0]
            
            # Extract key points for emotion (simplified)
            # Mouth corners, eyebrows, etc.
            emotion_features = []
            key_indices = [61, 291, 33, 263, 1, 152]  # Mouth and eye landmarks
            
            for idx in key_indices:
                landmark = face_landmarks.landmark[idx]
                emotion_features.extend([landmark.x, landmark.y, landmark.z])
            
            return emotion_features, results
        
        return None, None
    
    def predict_sign(self, landmarks):
        """Predict sign language gesture"""
        if len(landmarks) != 63:
            return None, 0.0
        
        landmarks_array = np.array(landmarks).reshape(1, -1)
        prediction = self.model.predict(landmarks_array, verbose=0)
        
        predicted_class = np.argmax(prediction[0])
        confidence = prediction[0][predicted_class]
        
        return self.sign_labels[predicted_class], confidence
    
    def estimate_emotion(self, face_features):
        """Estimate emotion from face landmarks (simplified)"""
        if face_features is None:
            return "Unknown", 0.0
        
        # Simple rule-based emotion detection
        # In practice, you'd use a trained model here
        mouth_y = face_features[1]  # Mouth corner Y position
        
        if mouth_y > 0.6:
            return "Happy", 0.7
        elif mouth_y < 0.4:
            return "Sad", 0.7
        else:
            return "Neutral", 0.8
    
    def process_frame(self, frame):
        """Process single frame for sign and emotion recognition"""
        # Extract hand landmarks
        hand_landmarks_list, hand_results = self.extract_hand_landmarks(frame)
        
        # Extract face landmarks
        face_features, face_results = self.extract_face_landmarks(frame)
        
        # Draw hand landmarks
        if hand_results.multi_hand_landmarks:
            for hand_landmarks in hand_results.multi_hand_landmarks:
                self.mp_drawing.draw_landmarks(
                    frame, 
                    hand_landmarks, 
                    self.mp_hands.HAND_CONNECTIONS
                )
        
        # Predict sign
        sign_text = "No hand detected"
        sign_confidence = 0.0
        
        if hand_landmarks_list:
            sign, confidence = self.predict_sign(hand_landmarks_list[0])
            if sign:
                sign_text = f"Sign: {sign}"
                sign_confidence = confidence
        
        # Predict emotion
        emotion_text = "No face detected"
        emotion_confidence = 0.0
        
        if face_features:
            emotion, emo_confidence = self.estimate_emotion(face_features)
            emotion_text = f"Emotion: {emotion}"
            emotion_confidence = emo_confidence
        
        return frame, sign_text, sign_confidence, emotion_text, emotion_confidence
    
    def run_webcam(self):
        """Run real-time sign language recognition from webcam"""
        cap = cv2.VideoCapture(0)
        
        print("Starting Sign Language Recognition...")
        print("Press 'q' to quit")
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process frame
            processed_frame, sign_text, sign_conf, emotion_text, emotion_conf = self.process_frame(frame)
            
            # Display results
            cv2.putText(
                processed_frame, 
                f"{sign_text} ({sign_conf:.2f})", 
                (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                1, 
                (0, 255, 0), 
                2
            )
            
            cv2.putText(
                processed_frame, 
                f"{emotion_text} ({emotion_conf:.2f})", 
                (10, 70), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                1, 
                (255, 0, 0), 
                2
            )
            
            cv2.imshow('Sign Language Recognition', processed_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
    
    def train(self, X_train, y_train, epochs=50, batch_size=32):
        """Train the model"""
        history = self.model.fit(
            X_train, 
            y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.2,
            verbose=1
        )
        return history
    
    def save_model(self, path='sign_language_model.h5'):
        """Save trained model"""
        self.model.save(path)
        print(f"Model saved to {path}")
    
    def load_model(self, path):
        """Load trained model"""
        self.model = keras.models.load_model(path)
        print(f"Model loaded from {path}")


def main():
    """Main function to run the recognizer"""
    recognizer = SignLanguageRecognizer()
    recognizer.run_webcam()


if __name__ == "__main__":
    main()
