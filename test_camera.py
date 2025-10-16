"""Simple camera test to check if webcam is accessible"""
import cv2
import sys

def test_camera(camera_index=0):
    """Test camera access"""
    print(f"Testing camera at index {camera_index}...")

    cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        print(f"Error: Could not open camera {camera_index}")
        return False

    # Try to set camera properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # Get actual camera properties
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    fps = cap.get(cv2.CAP_PROP_FPS)

    print(f"Camera opened successfully!")
    print(f"Resolution: {int(width)}x{int(height)}")
    print(f"FPS: {fps}")
    print("\nPress 'q' to quit")

    frame_count = 0
    while True:
        ret, frame = cap.read()

        if not ret:
            print(f"Error: Could not read frame (attempt {frame_count})")
            if frame_count > 10:
                break
            frame_count += 1
            continue

        # Add text to show camera is working
        cv2.putText(frame, "Camera Test - Press 'q' to quit",
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Frame: {frame_count}",
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow('Camera Test', frame)
        frame_count += 1

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Camera test completed successfully!")
    return True

if __name__ == "__main__":
    # Try different camera indices
    camera_index = 0
    if len(sys.argv) > 1:
        camera_index = int(sys.argv[1])

    print("=== Camera Test ===")
    if not test_camera(camera_index):
        print("\nTrying alternative camera indices...")
        for i in range(1, 5):
            print(f"\nTrying camera index {i}...")
            if test_camera(i):
                print(f"\nSuccess! Use camera index {i}")
                break
