"""
Emotion Classification Model using Deep Learning (CNN)
Trains and predicts emotions from facial expressions
"""
import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from config import config


class EmotionModel:
    """CNN-based emotion classification model"""

    def __init__(self, img_size=48, num_classes=7):
        """
        Initialize emotion model

        Args:
            img_size (int): Input image size
            num_classes (int): Number of emotion classes
        """
        self.img_size = img_size
        self.num_classes = num_classes
        self.model = None
        self.history = None

    def build_model(self):
        """Build CNN architecture for emotion classification"""
        model = models.Sequential([
            # First Convolutional Block
            layers.Conv2D(32, (3, 3), activation='relu', padding='same',
                         input_shape=(self.img_size, self.img_size, 1)),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # Second Convolutional Block
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # Third Convolutional Block
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # Fourth Convolutional Block
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # Fully Connected Layers
            layers.Flatten(),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(self.num_classes, activation='softmax')
        ])

        # Compile model
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=config.LEARNING_RATE),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        self.model = model
        return model

    def train(self, X_train, y_train, X_val, y_val, epochs=50, batch_size=32):
        """
        Train the emotion classification model

        Args:
            X_train: Training images
            y_train: Training labels (one-hot encoded)
            X_val: Validation images
            y_val: Validation labels (one-hot encoded)
            epochs: Number of training epochs
            batch_size: Batch size

        Returns:
            History object containing training metrics
        """
        if self.model is None:
            self.build_model()

        # Data augmentation
        train_datagen = ImageDataGenerator(
            rotation_range=15,
            width_shift_range=0.1,
            height_shift_range=0.1,
            shear_range=0.1,
            zoom_range=0.1,
            horizontal_flip=True,
            fill_mode='nearest'
        )

        # Callbacks
        callbacks = [
            ModelCheckpoint(
                config.EMOTION_MODEL_PATH,
                monitor='val_accuracy',
                save_best_only=True,
                mode='max',
                verbose=1
            ),
            EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            )
        ]

        # Train model
        self.history = self.model.fit(
            train_datagen.flow(X_train, y_train, batch_size=batch_size),
            validation_data=(X_val, y_val),
            epochs=epochs,
            callbacks=callbacks,
            verbose=1
        )

        return self.history

    def predict_emotion(self, face_array):
        """
        Predict emotion from face image

        Args:
            face_array: Preprocessed face image array

        Returns:
            tuple: (predicted_emotion, confidence_scores)
        """
        if self.model is None:
            raise ValueError("Model not loaded. Please load or train the model first.")

        # Ensure correct shape
        if len(face_array.shape) == 2:
            face_array = np.expand_dims(face_array, axis=-1)
        if len(face_array.shape) == 3:
            face_array = np.expand_dims(face_array, axis=0)

        # Predict
        predictions = self.model.predict(face_array, verbose=0)
        emotion_idx = np.argmax(predictions[0])
        emotion_label = config.EMOTION_LABELS[emotion_idx]
        confidence = predictions[0]

        return emotion_label, confidence

    def load_model(self, model_path=None):
        """
        Load pre-trained model

        Args:
            model_path: Path to saved model
        """
        if model_path is None:
            model_path = config.EMOTION_MODEL_PATH

        if os.path.exists(model_path):
            self.model = keras.models.load_model(model_path)
            print(f"Model loaded from {model_path}")
        else:
            print(f"Model file not found at {model_path}")

    def save_model(self, model_path=None):
        """
        Save trained model

        Args:
            model_path: Path to save model
        """
        if model_path is None:
            model_path = config.EMOTION_MODEL_PATH

        if self.model is not None:
            self.model.save(model_path)
            print(f"Model saved to {model_path}")
        else:
            print("No model to save. Please train or build the model first.")

    def plot_training_history(self):
        """Plot training history"""
        if self.history is None:
            print("No training history available.")
            return

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

        # Plot accuracy
        ax1.plot(self.history.history['accuracy'], label='Training Accuracy')
        ax1.plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        ax1.set_title('Model Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True)

        # Plot loss
        ax2.plot(self.history.history['loss'], label='Training Loss')
        ax2.plot(self.history.history['val_loss'], label='Validation Loss')
        ax2.set_title('Model Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True)

        plt.tight_layout()
        plt.savefig(os.path.join(config.MODELS_DIR, 'training_history.png'))
        plt.show()


def prepare_fer2013_data(data_path):
    """
    Prepare FER2013 dataset for training

    Args:
        data_path: Path to FER2013 CSV file

    Returns:
        tuple: (X_train, y_train, X_test, y_test)
    """
    import pandas as pd
    from tensorflow.keras.utils import to_categorical

    # Load data
    data = pd.read_csv(data_path)

    # Extract pixels and convert to numpy array
    pixels = data['pixels'].tolist()
    X = np.array([np.fromstring(pixel, dtype=int, sep=' ').reshape(48, 48)
                  for pixel in pixels])
    X = X.astype('float32') / 255.0
    X = np.expand_dims(X, axis=-1)

    # Extract labels
    y = to_categorical(data['emotion'].values, num_classes=7)

    # Split by usage column
    X_train = X[data['Usage'] == 'Training']
    y_train = y[data['Usage'] == 'Training']
    X_test = X[data['Usage'] == 'PublicTest']
    y_test = y[data['Usage'] == 'PublicTest']

    return X_train, y_train, X_test, y_test
