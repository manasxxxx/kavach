from transformers import AutoModel, AutoFeatureExtractor
import torch

try:
    print("Attempting to load AutoFeatureExtractor...")
    feature_extractor = AutoFeatureExtractor.from_pretrained("google/hear-pytorch")
    print("Feature Extractor loaded successfully.")
    print(feature_extractor)
except Exception as e:
    print(f"Failed to load Feature Extractor: {e}")

try:
    print("\nAttempting to load AutoModel...")
    model = AutoModel.from_pretrained("google/hear-pytorch")
    print("Model loaded successfully.")
    print("Model config:", model.config)
except Exception as e:
    print(f"Failed to load Model: {e}")
