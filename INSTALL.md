# Installation Guide for FaceMood

## Quick Start (Working Features)

The face detection and face recognition modules are fully working! Here's how to get started:

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Test Face Detection (No Training Required!)

Run the simple demo to test face detection on your webcam:

```bash
python3 demo_face_detection.py
```

This will:
- Open your webcam
- Detect faces in real-time
- Draw green boxes around detected faces
- Show face count
- Press 'q' to quit

### 3. Test Face Recognition

Capture some faces for recognition:

```bash
python3 facemood_app.py capture --name "Your Name" --num-images 10
```

Then list known faces:

```bash
python3 facemood_app.py list-faces
```

## Known Issue: TensorFlow/NumPy Compatibility

There's currently a NumPy 2.x compatibility issue with some packages in the existing Anaconda environment. This affects the emotion classification features that require TensorFlow.

### Workaround Options:

#### Option 1: Use a Fresh Virtual Environment (Recommended)

```bash
# Create new virtual environment
python3 -m venv facemood_env

# Activate it
source facemood_env/bin/activate  # On macOS/Linux
# OR
facemood_env\Scripts\activate  # On Windows

# Install dependencies
pip install -r requirements.txt
```

#### Option 2: Fix NumPy in Current Environment

```bash
# Reinstall all numpy-dependent packages
pip install --force-reinstall --no-cache-dir numpy==1.26.4
pip install --force-reinstall --no-cache-dir pandas bottleneck numexpr pyarrow
```

#### Option 3: Use Without Emotion Detection (Works Now!)

The face detection and face recognition features work perfectly. Just skip emotion detection for now:

```bash
# Face recognition only (works perfectly)
python3 facemood_app.py realtime --no-emotion
```

## What's Working Right Now

✅ **Face Detection** - Uses OpenCV Haar Cascade (no training needed)
✅ **Face Recognition** - Identify people using face encodings
✅ **Webcam Integration** - Real-time video processing
✅ **Face Database Management** - Capture and store known faces

## What Needs TensorFlow (Currently Has Issues)

⚠️ **Emotion Classification** - Requires TensorFlow/Keras
⚠️ **Model Training** - Requires TensorFlow/Keras

## Full Installation Steps (Clean Environment)

For complete functionality including emotion detection:

### 1. Create Virtual Environment

```bash
python3 -m venv facemood_env
source facemood_env/bin/activate
```

### 2. Install Dependencies

```bash
pip install numpy==1.26.4
pip install opencv-python
pip install face-recognition
pip install tensorflow==2.16.1
pip install keras
pip install scikit-learn matplotlib pillow pandas
```

### 3. Verify Installation

```bash
python3 -c "import cv2, face_recognition, tensorflow; print('All working!')"
```

### 4. Test Everything

```bash
# Test face detection
python3 demo_face_detection.py

# Capture faces
python3 facemood_app.py capture --name "Test User"

# Run full application (if TensorFlow works)
python3 facemood_app.py realtime
```

## Platform-Specific Notes

### macOS

```bash
# Install CMake for dlib
brew install cmake

# Install dependencies
pip install -r requirements.txt
```

### Ubuntu/Debian

```bash
# Install system dependencies
sudo apt-get update
sudo apt-get install cmake build-essential python3-dev

# Install Python packages
pip install -r requirements.txt
```

### Windows

1. Install Visual Studio Build Tools
2. Install CMake
3. Run: `pip install -r requirements.txt`

## Troubleshooting

### Camera Not Working

```bash
# Try different camera index
python3 demo_face_detection.py --camera 1
```

### dlib Installation Fails

```bash
# Install pre-compiled version
pip install dlib-binary
```

### TensorFlow Import Error

Use the virtual environment approach or run without emotion detection:

```bash
python3 facemood_app.py realtime --no-emotion
```

## Quick Demo Commands

```bash
# Face detection only (works now)
python3 demo_face_detection.py

# Capture your face
python3 facemood_app.py capture --name "Your Name" --num-images 10

# List known faces
python3 facemood_app.py list-faces

# Run real-time (without emotion if TensorFlow has issues)
python3 facemood_app.py realtime --no-emotion
```

## Getting Help

If you encounter issues:
1. Check this INSTALL.md file
2. Read USAGE_GUIDE.md for detailed usage
3. See README.md for project overview

## Summary

The FaceMood project is fully functional for face detection and recognition! The emotion classification feature requires a clean Python environment or the workarounds above. Start with the demo and gradually add features as you set up your environment.
