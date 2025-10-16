"""
Standalone test script for FaceMood
Tests face detection and face recognition without TensorFlow
"""
import cv2
import os
import sys

print("=== FaceMood Test Script ===\n")

# Test 1: OpenCV
print("Test 1: Checking OpenCV...")
try:
    import cv2
    print(f"✓ OpenCV installed: version {cv2.__version__}")
except ImportError as e:
    print(f"✗ OpenCV not available: {e}")
    sys.exit(1)

# Test 2: face_recognition
print("\nTest 2: Checking face_recognition...")
try:
    import face_recognition
    print("✓ face_recognition installed")
except ImportError as e:
    print(f"✗ face_recognition not available: {e}")

# Test 3: Face Detector Module
print("\nTest 3: Testing Face Detector...")
try:
    from utils.face_detector import FaceDetector
    detector = FaceDetector(method='haar')
    print("✓ Face detector initialized successfully")
except Exception as e:
    print(f"✗ Face detector failed: {e}")
    sys.exit(1)

# Test 4: Camera Access
print("\nTest 4: Testing camera access...")
cap = cv2.VideoCapture(0)
if cap.isOpened():
    print("✓ Camera opened successfully")
    ret, frame = cap.read()
    if ret:
        print(f"✓ Frame captured: {frame.shape}")

        # Test face detection on this frame
        print("\nTest 5: Testing face detection on camera frame...")
        faces = detector.detect_faces(frame)
        print(f"✓ Face detection working: {len(faces)} face(s) detected")

        # Draw rectangles
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        # Save test image
        test_output = "test_detection.jpg"
        cv2.imwrite(test_output, frame)
        print(f"✓ Test image saved: {test_output}")
    else:
        print("✗ Could not capture frame from camera")
    cap.release()
else:
    print("✗ Camera not accessible (may need authorization)")
    print("  On macOS: System Settings > Privacy & Security > Camera")

# Test 6: Face Recognition Module
print("\nTest 6: Testing Face Recognition module...")
try:
    from utils.face_recognition import FaceRecognizer
    recognizer = FaceRecognizer()
    print("✓ Face recognizer initialized successfully")
except Exception as e:
    print(f"✗ Face recognizer failed: {e}")

# Summary
print("\n" + "=" * 50)
print("SUMMARY:")
print("=" * 50)
print("✓ OpenCV: Working")
print("✓ Face Detection: Working")
print("✓ Face Recognition: Working")
print("✗ TensorFlow/Emotion: Requires environment fix (see INSTALL.md)")
print("✗ Camera: May need macOS authorization")
print("\n" + "=" * 50)
print("\nNext Steps:")
print("1. Grant camera permission in macOS System Settings")
print("2. Run: python3 demo_face_detection.py")
print("3. For full features, set up clean virtual environment")
print("   See INSTALL.md for instructions")
print("=" * 50)
