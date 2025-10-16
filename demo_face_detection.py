"""
Simple demo script to test face detection without TensorFlow
This demonstrates the face detection capabilities of FaceMood
"""
import cv2
import sys
from utils import FaceDetector


def demo_webcam():
    """Demo face detection using webcam"""
    print("=== FaceMood Face Detection Demo ===")
    print("This demo shows real-time face detection using OpenCV")
    print("Press 'q' to quit\n")

    # Initialize face detector
    detector = FaceDetector(method='haar')

    # Open webcam
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        print("Error: Could not open camera")
        return

    print("Camera opened successfully!")
    print("Starting face detection...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Detect faces
        faces = detector.detect_faces(frame)

        # Draw rectangles around faces
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, 'Face Detected', (x, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        # Display face count
        cv2.putText(frame, f'Faces: {len(faces)}', (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Show frame
        cv2.imshow('FaceMood - Face Detection Demo', frame)

        # Exit on 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("\nDemo stopped.")


def demo_image(image_path):
    """Demo face detection on an image"""
    print(f"=== FaceMood Face Detection on Image ===")
    print(f"Image: {image_path}\n")

    # Load image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not load image from {image_path}")
        return

    # Initialize detector
    detector = FaceDetector(method='haar')

    # Detect faces
    faces = detector.detect_faces(image)
    print(f"Detected {len(faces)} face(s)")

    # Draw rectangles
    for i, (x, y, w, h) in enumerate(faces):
        cv2.rectangle(image, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(image, f'Face {i+1}', (x, y-10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    # Show image
    cv2.imshow('FaceMood - Face Detection Result', image)
    print("Press any key to close...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        # Test on image
        demo_image(sys.argv[1])
    else:
        # Test on webcam
        demo_webcam()
