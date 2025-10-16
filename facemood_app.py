"""
FaceMood CLI Application
Command-line interface for FaceMood functionalities
"""
import argparse
import sys
import os
from config import config
from facemood_realtime import FaceMoodRealTime
from utils import FaceRecognizer
from models import EmotionModel


def realtime_detection(args):
    """Run real-time face and emotion detection"""
    app = FaceMoodRealTime(
        use_face_recognition=not args.no_face_recognition,
        use_emotion_detection=not args.no_emotion
    )
    app.run(camera_index=args.camera)


def train_emotion_model(args):
    """Train emotion classification model"""
    if not os.path.exists(args.data_path):
        print(f"Error: Data file not found at {args.data_path}")
        print("\nDownload FER2013 dataset from:")
        print("https://www.kaggle.com/datasets/msambare/fer2013")
        return

    from models.train_emotion_model import train_emotion_model
    train_emotion_model(args.data_path)


def capture_faces(args):
    """Capture face images for recognition training"""
    recognizer = FaceRecognizer()
    recognizer.capture_face_for_training(
        name=args.name,
        num_images=args.num_images
    )


def add_known_face(args):
    """Add a known face from image file"""
    recognizer = FaceRecognizer()
    recognizer.load_known_faces()
    success = recognizer.add_new_face(args.name, args.image_path)
    if success:
        print(f"Successfully added {args.name} to known faces")


def list_known_faces(args):
    """List all known faces"""
    recognizer = FaceRecognizer()
    recognizer.load_known_faces()

    if not recognizer.known_face_names:
        print("No known faces in database")
        return

    print(f"\nKnown faces ({len(recognizer.known_face_names)}):")
    unique_names = set(recognizer.known_face_names)
    for i, name in enumerate(sorted(unique_names), 1):
        count = recognizer.known_face_names.count(name)
        print(f"{i}. {name} ({count} encoding{'s' if count > 1 else ''})")


def test_emotion_model(args):
    """Test emotion model on a single image"""
    import cv2
    from utils import FaceDetector

    # Load image
    image = cv2.imread(args.image_path)
    if image is None:
        print(f"Error: Could not load image from {args.image_path}")
        return

    # Initialize components
    detector = FaceDetector(method='haar')
    emotion_model = EmotionModel(
        img_size=config.IMG_SIZE,
        num_classes=len(config.EMOTION_LABELS)
    )
    emotion_model.load_model()

    # Detect faces
    faces = detector.detect_faces(image)
    if len(faces) == 0:
        print("No faces detected in the image")
        return

    print(f"Detected {len(faces)} face(s)\n")

    # Process each face
    for i, (x, y, w, h) in enumerate(faces):
        face_roi = detector.extract_face_roi(image, (x, y, w, h))
        preprocessed_face = detector.preprocess_face(
            face_roi, target_size=(config.IMG_SIZE, config.IMG_SIZE)
        )

        emotion, confidence = emotion_model.predict_emotion(preprocessed_face)

        print(f"Face {i+1}:")
        print(f"  Primary Emotion: {emotion}")
        print(f"  Confidence Scores:")
        for label, conf in zip(config.EMOTION_LABELS, confidence):
            print(f"    {label}: {conf:.4f}")
        print()

        # Draw results
        cv2.rectangle(image, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(image, f"{emotion}", (x, y-10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    # Display image
    cv2.imshow('Emotion Detection Result', image)
    print("Press any key to close...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def main():
    """Main CLI function"""
    parser = argparse.ArgumentParser(
        description='FaceMood: Face Recognition & Emotion Classifier',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run real-time detection
  python facemood_app.py realtime

  # Run without face recognition
  python facemood_app.py realtime --no-face-recognition

  # Capture faces for training
  python facemood_app.py capture --name "John Doe" --num-images 10

  # Train emotion model
  python facemood_app.py train --data-path path/to/fer2013.csv

  # List known faces
  python facemood_app.py list-faces

  # Test emotion on image
  python facemood_app.py test-emotion --image-path photo.jpg
        """
    )

    subparsers = parser.add_subparsers(dest='command', help='Commands')

    # Real-time detection
    realtime_parser = subparsers.add_parser('realtime', help='Run real-time detection')
    realtime_parser.add_argument('--camera', type=int, default=0,
                                 help='Camera index (default: 0)')
    realtime_parser.add_argument('--no-face-recognition', action='store_true',
                                 help='Disable face recognition')
    realtime_parser.add_argument('--no-emotion', action='store_true',
                                 help='Disable emotion detection')

    # Train emotion model
    train_parser = subparsers.add_parser('train', help='Train emotion model')
    train_parser.add_argument('--data-path', required=True,
                             help='Path to FER2013 CSV file')

    # Capture faces
    capture_parser = subparsers.add_parser('capture', help='Capture face images')
    capture_parser.add_argument('--name', required=True,
                               help='Person\'s name')
    capture_parser.add_argument('--num-images', type=int, default=10,
                               help='Number of images to capture (default: 10)')

    # Add known face
    add_parser = subparsers.add_parser('add-face', help='Add known face from image')
    add_parser.add_argument('--name', required=True,
                           help='Person\'s name')
    add_parser.add_argument('--image-path', required=True,
                           help='Path to face image')

    # List known faces
    subparsers.add_parser('list-faces', help='List all known faces')

    # Test emotion
    test_parser = subparsers.add_parser('test-emotion', help='Test emotion on image')
    test_parser.add_argument('--image-path', required=True,
                            help='Path to image file')

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    # Execute command
    commands = {
        'realtime': realtime_detection,
        'train': train_emotion_model,
        'capture': capture_faces,
        'add-face': add_known_face,
        'list-faces': list_known_faces,
        'test-emotion': test_emotion_model
    }

    try:
        commands[args.command](args)
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
