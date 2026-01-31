"""
Train MLP Classifier on HeAR Embeddings.

Input: data/training/training_data.npz
Output: trained model and evaluation metrics
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib

# Paths
TRAIN_DATA_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "data", "training", "training_data.npz")
)
MODEL_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "models")
)
RESULTS_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "results")
)

# Configuration
HIDDEN_LAYERS = (512, 256)
MAX_ITER = 1000
RANDOM_STATE = 42

def load_data():
    """Load prepared training data."""
    print(f"Loading data from {TRAIN_DATA_PATH}...")
    data = np.load(TRAIN_DATA_PATH, allow_pickle=True)
    return data

def train_model(X_train, y_train):
    """Train MLP Classifier."""
    print(f"Training MLP Classifier (hidden_layers={HIDDEN_LAYERS})...")
    
    clf = MLPClassifier(
        hidden_layer_sizes=HIDDEN_LAYERS,
        activation='relu',
        solver='adam',
        alpha=0.0001,
        batch_size='auto',
        learning_rate='adaptive',
        learning_rate_init=0.001,
        max_iter=MAX_ITER,
        shuffle=True,
        random_state=RANDOM_STATE,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=10,
        verbose=True
    )
    
    clf.fit(X_train, y_train)
    return clf

def evaluate_model(clf, X_test, y_test, classes):
    """Evaluate model performance."""
    print("\nEvaluating model...")
    y_pred = clf.predict(X_test)
    
    # Accuracy
    acc = accuracy_score(y_test, y_pred)
    print(f"Test Accuracy: {acc:.4f}")
    
    # Classification Report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=classes))
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # Plot Confusion Matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    # Save plot
    os.makedirs(RESULTS_DIR, exist_ok=True)
    cm_path = os.path.join(RESULTS_DIR, "confusion_matrix.png")
    plt.savefig(cm_path)
    print(f"Confusion matrix saved to {cm_path}")
    
    return acc

def save_model(clf, classes):
    """Save trained model."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, "hear_mlp_classifier.joblib")
    
    joblib.dump({
        'model': clf,
        'classes': classes,
        'hidden_layers': HIDDEN_LAYERS
    }, model_path)
    
    print(f"Model saved to {model_path}")

def main():
    # Load data
    data = load_data()
    X_train = data['X_train']
    y_train = data['y_train']
    X_test = data['X_test']
    y_test = data['y_test']
    classes = data['classes']
    
    print(f"Train size: {X_train.shape}")
    print(f"Test size: {X_test.shape}")
    print(f"Classes: {classes}")
    
    # Train
    clf = train_model(X_train, y_train)
    
    # Evaluate
    evaluate_model(clf, X_test, y_test, classes)
    
    # Save
    save_model(clf, classes)
    
    print("\nTraining workflow complete!")

if __name__ == "__main__":
    main()
