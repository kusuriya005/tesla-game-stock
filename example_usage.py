"""
Example Usage of Sign Language Recognition System
Ví Dụ Sử Dụng Hệ Thống Nhận Diện Ngôn Ngữ Ký Hiệu
"""

from sign_language_recognition import SignLanguageRecognizer
import cv2
import numpy as np

def example_1_basic_usage():
    """Ví dụ 1: Sử dụng cơ bản với webcam"""
    print("Example 1: Basic Webcam Recognition")
    print("=" * 50)
    
    recognizer = SignLanguageRecognizer(model_path='sign_language_model.h5')
    recognizer.run_webcam()


def example_2_process_image():
    """Ví dụ 2: Xử lý ảnh tĩnh"""
    print("\nExample 2: Process Static Image")
    print("=" * 50)
    
    recognizer = SignLanguageRecognizer(model_path='sign_language_model.h5')
    
    # Đọc ảnh
    image_path = 'test_image.jpg'  # Thay đổi đường dẫn
    image = cv2.imread(image_path)
    
    if image is not None:
        # Xử lý ảnh
        processed_frame, sign_text, sign_conf, emotion_text, emotion_conf = recognizer.process_frame(image)
        
        print(f"Sign detected: {sign_text} (confidence: {sign_conf:.2f})")
        print(f"Emotion detected: {emotion_text} (confidence: {emotion_conf:.2f})")
        
        # Hiển thị kết quả
        cv2.imshow('Result', processed_frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        print(f"Could not read image: {image_path}")


def example_3_custom_training():
    """Ví dụ 3: Huấn luyện với dữ liệu tùy chỉnh"""
    print("\nExample 3: Custom Training")
    print("=" * 50)
    
    from train_sign_language import SignLanguageDataCollector
    from tensorflow.keras.utils import to_categorical
    
    collector = SignLanguageDataCollector()
    
    # Thu thập dữ liệu cho các ký hiệu A, B, C
    signs = ['A', 'B', 'C']
    X_train = []
    y_train = []
    
    for sign in signs:
        print(f"\nCollecting data for sign: {sign}")
        samples = collector.collect_data_from_webcam(sign, num_samples=30)
        
        for sample in samples:
            X_train.append(sample)
            y_train.append(ord(sign) - ord('A'))
    
    # Chuyển đổi dữ liệu
    X_train = np.array(X_train)
    y_train = to_categorical(y_train, 26)
    
    # Huấn luyện
    recognizer = SignLanguageRecognizer()
    print("\nTraining model...")
    history = recognizer.train(X_train, y_train, epochs=30)
    
    # Lưu model
    recognizer.save_model('custom_sign_model.h5')
    print("Training completed!")


def example_4_video_processing():
    """Ví dụ 4: Xử lý video file"""
    print("\nExample 4: Process Video File")
    print("=" * 50)
    
    recognizer = SignLanguageRecognizer(model_path='sign_language_model.h5')
    
    # Đọc video
    video_path = 'test_video.mp4'  # Thay đổi đường dẫn
    cap = cv2.VideoCapture(video_path)
    
    # Thiết lập video writer để lưu kết quả
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter('output_video.mp4', fourcc, 20.0, (640, 480))
    
    frame_count = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Xử lý frame
        processed_frame, sign_text, sign_conf, emotion_text, emotion_conf = recognizer.process_frame(frame)
        
        # Ghi frame đã xử lý
        out.write(processed_frame)
        
        frame_count += 1
        if frame_count % 30 == 0:
            print(f"Processed {frame_count} frames...")
    
    cap.release()
    out.release()
    print(f"Video processing completed! Output saved to: output_video.mp4")


def example_5_batch_prediction():
    """Ví dụ 5: Dự đoán hàng loạt"""
    print("\nExample 5: Batch Prediction")
    print("=" * 50)
    
    recognizer = SignLanguageRecognizer(model_path='sign_language_model.h5')
    
    # Tạo dữ liệu test giả (trong thực tế sẽ load từ file)
    test_landmarks = np.random.randn(10, 63)  # 10 samples
    
    predictions = []
    
    for i, landmarks in enumerate(test_landmarks):
        sign, confidence = recognizer.predict_sign(landmarks.tolist())
        predictions.append((sign, confidence))
        print(f"Sample {i+1}: {sign} (confidence: {confidence:.2f})")
    
    return predictions


def example_6_model_evaluation():
    """Ví dụ 6: Đánh giá model"""
    print("\nExample 6: Model Evaluation")
    print("=" * 50)
    
    from sklearn.metrics import classification_report, confusion_matrix
    from tensorflow.keras.utils import to_categorical
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    recognizer = SignLanguageRecognizer(model_path='sign_language_model.h5')
    
    # Tạo test data giả (trong thực tế sẽ load từ file)
    X_test = np.random.randn(100, 63)
    y_test = np.random.randint(0, 26, 100)
    y_test_cat = to_categorical(y_test, 26)
    
    # Đánh giá
    loss, accuracy = recognizer.model.evaluate(X_test, y_test_cat, verbose=0)
    print(f"Test Accuracy: {accuracy*100:.2f}%")
    print(f"Test Loss: {loss:.4f}")
    
    # Predictions
    y_pred = recognizer.model.predict(X_test, verbose=0)
    y_pred_classes = np.argmax(y_pred, axis=1)
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_classes, 
                                target_names=[chr(i) for i in range(ord('A'), ord('Z')+1)],
                                zero_division=0))
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred_classes)
    plt.figure(figsize=(15, 12))
    sns.heatmap(cm, annot=False, cmap='Blues', 
                xticklabels=[chr(i) for i in range(ord('A'), ord('Z')+1)],
                yticklabels=[chr(i) for i in range(ord('A'), ord('Z')+1)])
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig('confusion_matrix.png')
    print("\nConfusion matrix saved to: confusion_matrix.png")


def example_7_real_time_with_filters():
    """Ví dụ 7: Real-time với filters và effects"""
    print("\nExample 7: Real-time Recognition with Filters")
    print("=" * 50)
    
    recognizer = SignLanguageRecognizer(model_path='sign_language_model.h5')
    cap = cv2.VideoCapture(0)
    
    # Lịch sử predictions để làm mượt
    prediction_history = []
    history_size = 5
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Xử lý frame
        processed_frame, sign_text, sign_conf, emotion_text, emotion_conf = recognizer.process_frame(frame)
        
        # Thêm vào lịch sử
        if sign_conf > 0.5:
            prediction_history.append(sign_text)
            if len(prediction_history) > history_size:
                prediction_history.pop(0)
        
        # Tìm prediction phổ biến nhất
        if prediction_history:
            from collections import Counter
            most_common = Counter(prediction_history).most_common(1)[0][0]
            final_prediction = most_common
        else:
            final_prediction = sign_text
        
        # Vẽ UI đẹp hơn
        # Background cho text
        cv2.rectangle(processed_frame, (10, 10), (400, 100), (0, 0, 0), -1)
        
        # Text với màu sắc
        cv2.putText(processed_frame, f"Sign: {final_prediction}", 
                   (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(processed_frame, f"Confidence: {sign_conf:.2f}", 
                   (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Emotion
        cv2.rectangle(processed_frame, (10, 110), (400, 160), (0, 0, 0), -1)
        cv2.putText(processed_frame, f"{emotion_text}", 
                   (20, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
        
        cv2.imshow('Sign Language Recognition', processed_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()


def main():
    """Menu chính"""
    print("\n" + "="*60)
    print("SIGN LANGUAGE RECOGNITION - EXAMPLES")
    print("NHẬN DIỆN NGÔN NGỮ KÝ HIỆU - CÁC VÍ DỤ")
    print("="*60)
    
    print("\nChọn ví dụ để chạy / Choose an example to run:")
    print("1. Basic Webcam Recognition")
    print("2. Process Static Image")
    print("3. Custom Training")
    print("4. Process Video File")
    print("5. Batch Prediction")
    print("6. Model Evaluation")
    print("7. Real-time with Filters")
    print("0. Exit")
    
    choice = input("\nNhập lựa chọn / Enter choice (0-7): ")
    
    if choice == '1':
        example_1_basic_usage()
    elif choice == '2':
        example_2_process_image()
    elif choice == '3':
        example_3_custom_training()
    elif choice == '4':
        example_4_video_processing()
    elif choice == '5':
        example_5_batch_prediction()
    elif choice == '6':
        example_6_model_evaluation()
    elif choice == '7':
        example_7_real_time_with_filters()
    elif choice == '0':
        print("Goodbye!")
    else:
        print("Lựa chọn không hợp lệ / Invalid choice!")


if __name__ == "__main__":
    main()
