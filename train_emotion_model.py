"""
Script to train the emotion classification model
Run this script to train the model on FER2013 dataset
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.emotion_model import EmotionModel, prepare_fer2013_data
from config import config


def train_emotion_model(data_path):
    """
    Train emotion classification model

    Args:
        data_path: Path to FER2013 CSV file
    """
    print("Loading and preparing data...")
    X_train, y_train, X_test, y_test = prepare_fer2013_data(data_path)

    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")

    # Initialize model
    print("\nBuilding model architecture...")
    emotion_model = EmotionModel(img_size=config.IMG_SIZE, num_classes=len(config.EMOTION_LABELS))
    emotion_model.build_model()

    # Print model summary
    emotion_model.model.summary()

    # Train model
    print("\nStarting training...")
    emotion_model.train(
        X_train, y_train,
        X_test, y_test,
        epochs=config.EPOCHS,
        batch_size=config.BATCH_SIZE
    )

    # Save model
    print("\nSaving model...")
    emotion_model.save_model()

    # Plot training history
    print("\nPlotting training history...")
    emotion_model.plot_training_history()

    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_loss, test_accuracy = emotion_model.model.evaluate(X_test, y_test)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")

    print("\nTraining completed successfully!")


if __name__ == "__main__":
    # Check if data path is provided
    if len(sys.argv) < 2:
        print("Usage: python train_emotion_model.py <path_to_fer2013.csv>")
        print("\nNote: You can download the FER2013 dataset from Kaggle:")
        print("https://www.kaggle.com/datasets/msambare/fer2013")
        sys.exit(1)

    data_path = sys.argv[1]

    if not os.path.exists(data_path):
        print(f"Error: Data file not found at {data_path}")
        sys.exit(1)

    train_emotion_model(data_path)
