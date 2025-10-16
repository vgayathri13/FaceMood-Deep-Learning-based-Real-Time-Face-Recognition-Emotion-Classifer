"""
Train emotion model using FER2013 dataset in folder structure
Dataset should be organized as:
    train/
        angry/
        disgust/
        fear/
        happy/
        sad/
        surprise/
        neutral/
    test/
        angry/
        ...
"""
import os
import sys
import numpy as np
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt
from config import config
from models.emotion_model import EmotionModel


def train_from_folders(train_dir, test_dir):
    """
    Train emotion model from folder structure

    Args:
        train_dir: Path to training data directory
        test_dir: Path to test data directory
    """
    print("=== Training Emotion Model from Folders ===\n")

    # Check directories
    if not os.path.exists(train_dir):
        print(f"Error: Training directory not found: {train_dir}")
        return

    if not os.path.exists(test_dir):
        print(f"Error: Test directory not found: {test_dir}")
        return

    # Count images
    print("Scanning dataset...")
    train_count = sum([len(files) for r, d, files in os.walk(train_dir)])
    test_count = sum([len(files) for r, d, files in os.walk(test_dir)])

    print(f"Training images: {train_count}")
    print(f"Test images: {test_count}")

    # Data generators with augmentation for training
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        fill_mode='nearest'
    )

    # Only rescaling for test data
    test_datagen = ImageDataGenerator(rescale=1./255)

    # Create generators
    print("\nLoading training data...")
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(config.IMG_SIZE, config.IMG_SIZE),
        color_mode='grayscale',
        batch_size=config.BATCH_SIZE,
        class_mode='categorical',
        shuffle=True
    )

    print("Loading test data...")
    test_generator = test_datagen.flow_from_directory(
        test_dir,
        target_size=(config.IMG_SIZE, config.IMG_SIZE),
        color_mode='grayscale',
        batch_size=config.BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )

    # Print class indices
    print(f"\nClass indices: {train_generator.class_indices}")
    print(f"Number of classes: {len(train_generator.class_indices)}")

    # Initialize and build model
    print("\nBuilding model architecture...")
    emotion_model = EmotionModel(
        img_size=config.IMG_SIZE,
        num_classes=len(train_generator.class_indices)
    )
    emotion_model.build_model()

    # Print model summary
    emotion_model.model.summary()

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

    # Calculate steps
    steps_per_epoch = train_generator.n // train_generator.batch_size
    validation_steps = test_generator.n // test_generator.batch_size

    print(f"\nTraining configuration:")
    print(f"  Epochs: {config.EPOCHS}")
    print(f"  Batch size: {config.BATCH_SIZE}")
    print(f"  Steps per epoch: {steps_per_epoch}")
    print(f"  Validation steps: {validation_steps}")

    # Train model
    print("\n" + "="*50)
    print("Starting training...")
    print("="*50 + "\n")

    history = emotion_model.model.fit(
        train_generator,
        steps_per_epoch=steps_per_epoch,
        epochs=config.EPOCHS,
        validation_data=test_generator,
        validation_steps=validation_steps,
        callbacks=callbacks,
        verbose=1
    )

    # Save model
    print("\nSaving final model...")
    emotion_model.save_model()

    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_loss, test_accuracy = emotion_model.model.evaluate(test_generator, verbose=1)
    print(f"\nTest Results:")
    print(f"  Loss: {test_loss:.4f}")
    print(f"  Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")

    # Plot training history
    print("\nPlotting training history...")
    plot_history(history)

    print("\n" + "="*50)
    print("Training completed successfully!")
    print("="*50)
    print(f"\nModel saved to: {config.EMOTION_MODEL_PATH}")


def plot_history(history):
    """Plot training history"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Plot accuracy
    ax1.plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
    ax1.plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
    ax1.set_title('Model Accuracy', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Accuracy', fontsize=12)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    # Plot loss
    ax2.plot(history.history['loss'], label='Training Loss', linewidth=2)
    ax2.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    ax2.set_title('Model Loss', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Loss', fontsize=12)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    # Save figure
    plot_path = os.path.join(config.MODELS_DIR, 'training_history.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Training plots saved to: {plot_path}")

    try:
        plt.show()
    except:
        print("Display not available, plot saved to file.")


if __name__ == "__main__":
    # Default paths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    default_train_dir = os.path.join(base_dir, 'FER2013', 'train')
    default_test_dir = os.path.join(base_dir, 'FER2013', 'test')

    if len(sys.argv) > 1:
        train_dir = sys.argv[1]
        test_dir = sys.argv[2] if len(sys.argv) > 2 else train_dir.replace('train', 'test')
    else:
        train_dir = default_train_dir
        test_dir = default_test_dir

    print(f"Train directory: {train_dir}")
    print(f"Test directory: {test_dir}")

    train_from_folders(train_dir, test_dir)
