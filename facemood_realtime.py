"""
FaceMood Real-Time Application
Real-time face recognition and emotion classification from webcam
"""
import cv2
import numpy as np
import sys
import os
from config import config
from utils import FaceDetector, FaceRecognizer
from models import EmotionModel


class FaceMoodRealTime:
    """Real-time face recognition and emotion classification"""

    def __init__(self, use_face_recognition=True, use_emotion_detection=True):
        """
        Initialize FaceMood application

        Args:
            use_face_recognition: Enable face recognition
            use_emotion_detection: Enable emotion detection
        """
        self.use_face_recognition = use_face_recognition
        self.use_emotion_detection = use_emotion_detection

        # Initialize face detector
        print("Initializing face detector...")
        self.face_detector = FaceDetector(method='haar')

        # Initialize face recognizer
        if self.use_face_recognition:
            print("Initializing face recognizer...")
            self.face_recognizer = FaceRecognizer()
            self.face_recognizer.load_known_faces()

        # Initialize emotion model
        if self.use_emotion_detection:
            print("Loading emotion model...")
            self.emotion_model = EmotionModel(
                img_size=config.IMG_SIZE,
                num_classes=len(config.EMOTION_LABELS)
            )
            self.emotion_model.load_model()

        print("Initialization complete!")

    def process_frame(self, frame):
        """
        Process a single frame

        Args:
            frame: Input frame (BGR)

        Returns:
            Processed frame with annotations
        """
        # Detect faces using OpenCV
        faces = self.face_detector.detect_faces(frame)

        face_names = []
        emotions = []

        # Process each detected face
        for (x, y, w, h) in faces:
            # Face recognition
            if self.use_face_recognition:
                # Use face_recognition library for better accuracy
                face_locations, names = self.face_recognizer.recognize_faces(frame)
                if names:
                    face_names = names
            else:
                face_names = ["Face"] * len(faces)

            # Emotion detection
            if self.use_emotion_detection:
                face_roi = self.face_detector.extract_face_roi(frame, (x, y, w, h))
                preprocessed_face = self.face_detector.preprocess_face(
                    face_roi, target_size=(config.IMG_SIZE, config.IMG_SIZE)
                )

                emotion, confidence = self.emotion_model.predict_emotion(preprocessed_face)
                emotions.append(emotion)

                # Draw emotion confidence bars
                self.draw_emotion_bar(frame, confidence, x, y, w)
            else:
                emotions = [""] * len(faces)

        # Draw results
        if self.use_face_recognition and face_names:
            frame = self.face_recognizer.draw_results(frame, face_locations, face_names, emotions)
        else:
            # Draw using OpenCV detections
            for i, (x, y, w, h) in enumerate(faces):
                # Draw rectangle
                color = (0, 255, 0)
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

                # Draw label
                if i < len(emotions):
                    label = emotions[i]
                    cv2.rectangle(frame, (x, y-35), (x+w, y), color, cv2.FILLED)
                    cv2.putText(frame, label, (x+6, y-6),
                               cv2.FONT_HERSHEY_DUPLEX, 0.6, config.TEXT_COLOR, 1)

        return frame

    def draw_emotion_bar(self, frame, confidence, x, y, w):
        """
        Draw emotion confidence bars

        Args:
            frame: Input frame
            confidence: Confidence scores for each emotion
            x, y, w: Face bounding box coordinates
        """
        bar_height = 15
        bar_margin = 5
        start_y = y - (len(config.EMOTION_LABELS) * (bar_height + bar_margin)) - 10

        for i, (emotion, conf) in enumerate(zip(config.EMOTION_LABELS, confidence)):
            bar_y = start_y + i * (bar_height + bar_margin)
            bar_width = int(conf * w)

            # Draw background
            cv2.rectangle(frame, (x, bar_y), (x + w, bar_y + bar_height),
                         (50, 50, 50), -1)

            # Draw confidence bar
            color = self.get_emotion_color(emotion)
            cv2.rectangle(frame, (x, bar_y), (x + bar_width, bar_y + bar_height),
                         color, -1)

            # Draw text
            text = f"{emotion}: {conf:.2f}"
            cv2.putText(frame, text, (x + w + 10, bar_y + 12),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    def get_emotion_color(self, emotion):
        """Get color for emotion"""
        colors = {
            'Happy': (0, 255, 0),
            'Sad': (255, 0, 0),
            'Angry': (0, 0, 255),
            'Surprise': (255, 255, 0),
            'Fear': (128, 0, 128),
            'Disgust': (0, 128, 128),
            'Neutral': (128, 128, 128)
        }
        return colors.get(emotion, (255, 255, 255))

    def run(self, camera_index=None, show_fps=True):
        """
        Run real-time face mood detection

        Args:
            camera_index: Camera index (default from config)
            show_fps: Show FPS counter
        """
        if camera_index is None:
            camera_index = config.CAMERA_INDEX

        # Open webcam
        cap = cv2.VideoCapture(camera_index)

        if not cap.isOpened():
            print("Error: Could not open camera")
            return

        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        # Give camera time to initialize
        import time
        print("Waiting for camera to initialize...")
        time.sleep(2)

        # Read and discard a few frames to let camera warm up
        for i in range(5):
            ret, _ = cap.read()
            if not ret:
                print(f"Warming up camera... attempt {i+1}/5")
                time.sleep(0.5)

        print("\n=== FaceMood Real-Time Detection ===")
        print("Press 'q' to quit")
        print("Press 's' to save screenshot")
        print("Press 'c' to capture new face for recognition")
        print("\nStarting...")

        # FPS calculation
        fps = 0
        frame_count = 0
        start_time = time.time()
        retry_count = 0
        max_retries = 10

        while True:
            ret, frame = cap.read()
            if not ret:
                retry_count += 1
                if retry_count > max_retries:
                    print(f"Error: Could not read frame after {max_retries} attempts")
                    break
                print(f"Retrying frame read... ({retry_count}/{max_retries})")
                time.sleep(0.1)
                continue

            # Reset retry counter on successful read
            retry_count = 0

            # Process frame
            processed_frame = self.process_frame(frame)

            # Calculate FPS
            frame_count += 1
            elapsed_time = time.time() - start_time
            if elapsed_time > 1.0:
                fps = frame_count / elapsed_time
                frame_count = 0
                start_time = time.time()

            # Display FPS
            if show_fps:
                cv2.putText(processed_frame, f"FPS: {fps:.1f}",
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # Display frame
            cv2.imshow('FaceMood - Real-Time Detection', processed_frame)

            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                filename = f"screenshot_{int(time.time())}.jpg"
                cv2.imwrite(filename, processed_frame)
                print(f"Screenshot saved: {filename}")
            elif key == ord('c'):
                name = input("\nEnter person's name: ")
                self.face_recognizer.capture_face_for_training(name)
                self.face_recognizer.load_known_faces()

        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        print("\nFaceMood stopped.")


def main():
    """Main function"""
    print("=== FaceMood: Face Recognition & Emotion Classifier ===\n")

    # Parse arguments
    use_face_recognition = True
    use_emotion_detection = True

    if len(sys.argv) > 1:
        if '--no-face-recognition' in sys.argv:
            use_face_recognition = False
        if '--no-emotion' in sys.argv:
            use_emotion_detection = False

    # Initialize and run
    try:
        app = FaceMoodRealTime(
            use_face_recognition=use_face_recognition,
            use_emotion_detection=use_emotion_detection
        )
        app.run()
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
