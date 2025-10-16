# FaceMood: Deep Learning-based Real-Time Face Recognition & Emotion Classifier

A comprehensive Python application that performs real-time face recognition and emotion classification using deep learning and computer vision techniques.

## Features

- **Real-Time Face Detection**: Uses OpenCV's Haar Cascade and DNN models for fast and accurate face detection
- **Face Recognition**: Identifies known individuals using face encodings with the `face_recognition` library
- **Emotion Classification**: Classifies emotions (Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral) using a custom CNN model
- **Live Webcam Processing**: Real-time processing of video streams with FPS display
- **Training Pipeline**: Complete training pipeline for emotion classification models
- **Face Database Management**: Easy capture and management of known faces
- **Confidence Visualization**: Visual confidence bars for emotion predictions

## Architecture

```
FaceMood/
├── config/
│   ├── __init__.py
│   └── config.py              # Configuration parameters
├── models/
│   ├── __init__.py
│   ├── emotion_model.py       # CNN emotion classifier
│   └── train_emotion_model.py # Training script
├── utils/
│   ├── __init__.py
│   ├── face_detector.py       # Face detection module
│   └── face_recognition.py    # Face recognition module
├── data/
│   ├── faces/                 # Known faces database
│   └── emotions/              # Training data
├── facemood_realtime.py       # Real-time processing engine
├── facemood_app.py            # CLI application
├── requirements.txt           # Dependencies
└── README.md                  # This file
```

## Technologies Used

- **Python 3.8+**
- **TensorFlow/Keras**: Deep learning framework for emotion classification
- **OpenCV**: Computer vision library for face detection and video processing
- **face_recognition**: Face recognition and encoding
- **NumPy**: Numerical computing
- **scikit-learn**: Machine learning utilities
- **dlib**: Face recognition backend

## Installation

### 1. Clone or Download the Project

```bash
cd FaceMood
```

### 2. Create Virtual Environment (Recommended)

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

**Note**: Installing `dlib` might require additional dependencies:
- **macOS**: `brew install cmake`
- **Ubuntu/Debian**: `sudo apt-get install cmake build-essential`
- **Windows**: Install Visual Studio Build Tools

## Quick Start

### 1. Run Real-Time Detection

```bash
python facemood_app.py realtime
```

This will start the webcam and display real-time face detection with emotion classification.

**Controls**:
- Press `q` to quit
- Press `s` to save screenshot
- Press `c` to capture new face for recognition

### 2. Add Known Faces

#### Option A: Capture from Webcam
```bash
python facemood_app.py capture --name "John Doe" --num-images 10
```

#### Option B: Add from Image File
```bash
python facemood_app.py add-face --name "Jane Smith" --image-path photo.jpg
```

### 3. List Known Faces

```bash
python facemood_app.py list-faces
```

### 4. Test Emotion Detection on Image

```bash
python facemood_app.py test-emotion --image-path test_photo.jpg
```

## Training Your Own Emotion Model

### 1. Download FER2013 Dataset

Download the FER2013 dataset from [Kaggle](https://www.kaggle.com/datasets/msambare/fer2013)

### 2. Train the Model

```bash
python facemood_app.py train --data-path path/to/fer2013.csv
```

The training process will:
- Build a CNN model with data augmentation
- Train on FER2013 dataset
- Save the best model based on validation accuracy
- Generate training history plots

## CNN Architecture

The emotion classification model uses a deep CNN architecture:

```
Input (48x48x1 grayscale image)
  ↓
Conv2D(32) → BatchNorm → Conv2D(32) → BatchNorm → MaxPool → Dropout(0.25)
  ↓
Conv2D(64) → BatchNorm → Conv2D(64) → BatchNorm → MaxPool → Dropout(0.25)
  ↓
Conv2D(128) → BatchNorm → Conv2D(128) → BatchNorm → MaxPool → Dropout(0.25)
  ↓
Conv2D(256) → BatchNorm → Conv2D(256) → BatchNorm → MaxPool → Dropout(0.25)
  ↓
Flatten → Dense(512) → BatchNorm → Dropout(0.5)
  ↓
Dense(256) → BatchNorm → Dropout(0.5)
  ↓
Dense(7, softmax) → Output (7 emotions)
```

## Configuration

Edit `config/config.py` to customize:

```python
# Emotion labels
EMOTION_LABELS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# Model parameters
IMG_SIZE = 48
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.001

# Face detection parameters
FACE_DETECTION_CONFIDENCE = 0.5
FACE_SCALEFACTOR = 1.1
FACE_MINNEIGHBORS = 5

# Video parameters
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
```

## Command-Line Interface

### Available Commands

```bash
# Real-time detection
python facemood_app.py realtime [--camera 0] [--no-face-recognition] [--no-emotion]

# Train emotion model
python facemood_app.py train --data-path path/to/fer2013.csv

# Capture faces for recognition
python facemood_app.py capture --name "Name" [--num-images 10]

# Add face from image
python facemood_app.py add-face --name "Name" --image-path image.jpg

# List known faces
python facemood_app.py list-faces

# Test emotion on image
python facemood_app.py test-emotion --image-path image.jpg
```

## Usage Examples

### Example 1: Face Recognition Only
```bash
python facemood_app.py realtime --no-emotion
```

### Example 2: Emotion Detection Only
```bash
python facemood_app.py realtime --no-face-recognition
```

### Example 3: Use Different Camera
```bash
python facemood_app.py realtime --camera 1
```

## Troubleshooting

### Camera Not Working
- Check camera permissions in system settings
- Try different camera index: `--camera 1` or `--camera 2`
- Ensure no other application is using the camera

### dlib Installation Fails
- Install CMake: `pip install cmake`
- On Windows, install Visual Studio Build Tools
- Alternatively, use pre-compiled wheels: `pip install dlib-binary`

### Model Not Found
- Train the model first using `python facemood_app.py train --data-path fer2013.csv`
- Or download a pre-trained model and place it in `models/emotion_model.h5`

### Low FPS
- Use `--no-face-recognition` for faster processing
- Reduce frame size in `config/config.py`
- Use GPU acceleration if available

## Performance

- **Face Detection**: ~30 FPS (Haar Cascade) / ~15 FPS (DNN)
- **Emotion Classification**: ~60ms per face (CPU) / ~10ms per face (GPU)
- **Face Recognition**: ~100ms per face
- **Overall Real-Time**: 15-30 FPS with all features enabled

## Dataset

The emotion classification model is trained on the **FER2013** dataset:
- 35,887 grayscale images (48x48 pixels)
- 7 emotion categories
- Training set: 28,709 images
- Validation set: 3,589 images
- Test set: 3,589 images

## Contributing

Contributions are welcome! Areas for improvement:
- Add more emotion categories
- Implement attention mechanisms
- Add face tracking for better stability
- Create web interface
- Add batch processing for videos
- Implement data augmentation strategies

## License

This project is open source and available for educational purposes.

## Acknowledgments

- FER2013 dataset creators
- OpenCV community
- face_recognition library by Adam Geitgey
- TensorFlow/Keras teams

## Contact

For questions, issues, or suggestions, please open an issue in the repository.

---

**Happy Face Mood Detection!**
