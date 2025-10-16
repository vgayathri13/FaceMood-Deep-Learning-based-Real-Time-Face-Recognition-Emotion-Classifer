# FaceMood Usage Guide

Complete guide to using the FaceMood application.

## Table of Contents
1. [Installation](#installation)
2. [Quick Start](#quick-start)
3. [Face Recognition Setup](#face-recognition-setup)
4. [Training Emotion Model](#training-emotion-model)
5. [Real-Time Detection](#real-time-detection)
6. [Advanced Usage](#advanced-usage)

## Installation

### Step 1: Install Python Dependencies

```bash
cd FaceMood
pip install -r requirements.txt
```

### Step 2: Verify Installation

```bash
python -c "import cv2, face_recognition, tensorflow; print('All dependencies installed successfully!')"
```

## Quick Start

### Scenario 1: Test Emotion Detection on an Image

1. Have a test image ready (or use your photo)
2. Run the test command:

```bash
python facemood_app.py test-emotion --image-path your_photo.jpg
```

3. The app will:
   - Detect faces in the image
   - Classify emotions for each face
   - Display confidence scores
   - Show the annotated image

### Scenario 2: Real-Time Emotion Detection (No Face Recognition)

```bash
python facemood_app.py realtime --no-face-recognition
```

This mode:
- Detects faces in real-time
- Classifies emotions
- Shows confidence bars
- No need for face database

## Face Recognition Setup

### Method 1: Capture Faces from Webcam

This is the recommended method for building your face database.

```bash
# Capture 10 images of a person
python facemood_app.py capture --name "John Doe" --num-images 10
```

**During Capture**:
1. Position your face clearly in frame
2. Press SPACEBAR to capture each image
3. Try different angles and expressions
4. Press ESC to cancel

**Tips**:
- Ensure good lighting
- Look at different angles
- Capture various expressions
- Keep face clearly visible

### Method 2: Add Face from Image File

If you already have photos:

```bash
python facemood_app.py add-face --name "Jane Smith" --image-path jane.jpg
```

### Verify Your Face Database

```bash
python facemood_app.py list-faces
```

Output example:
```
Known faces (2):
1. Jane Smith (1 encoding)
2. John Doe (10 encodings)
```

## Training Emotion Model

### Step 1: Download FER2013 Dataset

1. Go to [Kaggle FER2013](https://www.kaggle.com/datasets/msambare/fer2013)
2. Download `fer2013.csv`
3. Place it in a known location

### Step 2: Train the Model

```bash
python facemood_app.py train --data-path /path/to/fer2013.csv
```

**Training Process**:
- Model architecture will be displayed
- Training progress shown for each epoch
- Best model saved automatically
- Training history plot generated
- Final test accuracy displayed

**Expected Results**:
- Training time: 1-2 hours (CPU) / 15-30 minutes (GPU)
- Expected accuracy: 60-70% on test set
- Model saved to: `models/emotion_model.h5`

### Step 3: Verify Model

```bash
# Test on a sample image
python facemood_app.py test-emotion --image-path test.jpg
```

## Real-Time Detection

### Full Feature Mode

All features enabled (face recognition + emotion detection):

```bash
python facemood_app.py realtime
```

**Screen Display**:
- Green boxes: Known faces
- Red boxes: Unknown faces
- Face names displayed
- Emotion labels shown
- Confidence bars (if enabled)
- FPS counter

**Keyboard Controls**:
- `q`: Quit application
- `s`: Save screenshot (with timestamp)
- `c`: Capture new face for training

### Face Recognition Only

```bash
python facemood_app.py realtime --no-emotion
```

Useful when:
- You only need to identify people
- Want maximum performance
- Emotion model not trained yet

### Emotion Detection Only

```bash
python facemood_app.py realtime --no-face-recognition
```

Useful when:
- You don't need to identify people
- Want to analyze emotions only
- No face database available

### Using Different Camera

```bash
# Use external USB camera
python facemood_app.py realtime --camera 1

# Try camera index 2
python facemood_app.py realtime --camera 2
```

## Advanced Usage

### Batch Processing Images

Create a simple script for batch processing:

```python
from facemood_app import FaceMoodRealTime
import cv2
import glob

# Initialize
app = FaceMoodRealTime()

# Process all images in folder
for img_path in glob.glob("images/*.jpg"):
    frame = cv2.imread(img_path)
    result = app.process_frame(frame)

    # Save result
    output_path = f"output/{img_path}"
    cv2.imwrite(output_path, result)
```

### Custom Configuration

Edit `config/config.py` to customize:

```python
# Change image size for emotion model
IMG_SIZE = 64  # Larger size, better accuracy, slower

# Adjust face detection sensitivity
FACE_MINNEIGHBORS = 3  # Lower = more detections, more false positives

# Change video resolution
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
```

### Using Pre-trained Model

If you have a pre-trained model:

1. Place `emotion_model.h5` in `models/` directory
2. Run real-time detection normally

### Export Face Encodings

Face encodings are automatically saved to:
```
models/face_encodings.pkl
```

To backup or transfer:
```bash
cp models/face_encodings.pkl backup/face_encodings_backup.pkl
```

## Performance Optimization

### For Better FPS

1. **Use Haar Cascade** (already default)
   - Faster than DNN
   - Good enough for most cases

2. **Reduce Frame Size**
   ```python
   # In config/config.py
   FRAME_WIDTH = 320
   FRAME_HEIGHT = 240
   ```

3. **Disable Unused Features**
   ```bash
   # If you don't need face recognition
   python facemood_app.py realtime --no-face-recognition
   ```

4. **Use GPU**
   - Install TensorFlow GPU version
   - Significant speed improvement for emotion detection

### For Better Accuracy

1. **Use More Training Data**
   - Capture 15-20 images per person
   - Various angles and lighting

2. **Train Longer**
   ```python
   # In config/config.py
   EPOCHS = 100
   ```

3. **Use DNN for Face Detection**
   ```python
   # In facemood_realtime.py
   self.face_detector = FaceDetector(method='dnn')
   ```

## Troubleshooting

### "No faces detected"
- Ensure good lighting
- Move closer to camera
- Adjust `FACE_MINNEIGHBORS` in config (lower = more sensitive)

### "Model not found"
- Train the model first
- Or place pre-trained model in `models/` directory

### Low FPS
- Reduce frame resolution
- Disable face recognition
- Use GPU acceleration

### Recognition Not Working
- Ensure faces are captured clearly
- Capture more images per person
- Check lighting conditions

### Camera Not Opening
- Check camera permissions
- Try different camera index
- Ensure camera not used by another app

## Common Workflows

### Workflow 1: First Time Setup (Emotion Only)

```bash
# 1. Test installation
python facemood_app.py test-emotion --image-path test.jpg

# 2. If model missing, train it
python facemood_app.py train --data-path fer2013.csv

# 3. Run real-time
python facemood_app.py realtime --no-face-recognition
```

### Workflow 2: Face Recognition Setup

```bash
# 1. Capture faces for each person
python facemood_app.py capture --name "Person1" --num-images 10
python facemood_app.py capture --name "Person2" --num-images 10

# 2. Verify database
python facemood_app.py list-faces

# 3. Run with face recognition
python facemood_app.py realtime
```

### Workflow 3: Full System Demo

```bash
# With everything enabled
python facemood_app.py realtime

# During demo:
# - Press 's' to save interesting moments
# - Press 'c' to add new person on-the-fly
# - Press 'q' to quit
```

## Tips and Best Practices

### For Face Recognition
- Good lighting is crucial
- Capture faces at multiple angles
- Update database when appearance changes
- 10-15 images per person is optimal

### For Emotion Detection
- Ensure clear face visibility
- Frontal faces work best
- Model works on grayscale
- May need fine-tuning for specific use cases

### For Production Use
- Test thoroughly in target environment
- Consider privacy implications
- Add error handling
- Log important events
- Regular model updates

## Next Steps

1. **Collect Your Data**: Capture faces of people you want to recognize
2. **Train Model**: If needed, train emotion model on FER2013
3. **Test & Iterate**: Test in real conditions, adjust parameters
4. **Deploy**: Use in your application or project

For more information, see the main README.md file.
