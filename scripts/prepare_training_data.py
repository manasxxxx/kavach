"""
Per-Chunk Classification - Prepare Training Data

Each 2-second audio segment is treated as an individual training sample.
This approach preserves localized signals (e.g., a single cough event)
that would be diluted by averaging.

IMPORTANT: Split by SOURCE FILE, not segment. All segments from the same
audio file go to the same split to prevent data leakage.

Input: HeAR embeddings from data/embeddings/hear_embeddings.npz
Output: X (features) and y (labels) arrays ready for training
"""

import numpy as np
import re
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder
import os

# Paths
EMBEDDINGS_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "data", "embeddings", "hear_embeddings.npz")
)
OUTPUT_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "data", "training")
)

# Label mapping (for consistency)
LABEL_MAP = {
    "breathing_deep": "breathing_normal",
    "breathing_shallow": "breathing_distress", 
    "cough_deep": "cough_deep",
    "cough_shallow": "cough_shallow",
    "silence": "silence",
    # Direct mappings (already correct from preprocessing)
    "breathing_normal": "breathing_normal",
    "breathing_distress": "breathing_distress",
}


def load_embeddings():
    """
    Load HeAR embeddings from npz file.
    
    Returns:
        embeddings: (N, 1024) - one row per 2-second segment
        labels: (N,) - label per segment
        file_paths: (N,) - source file path per segment
    """
    print(f"Loading embeddings from {EMBEDDINGS_PATH}...")
    data = np.load(EMBEDDINGS_PATH, allow_pickle=True)
    
    embeddings = data['embeddings']
    labels = data['labels']
    file_paths = data['file_paths']
    
    print(f"Loaded {len(embeddings)} embeddings of dimension {embeddings.shape[1]}")
    return embeddings, labels, file_paths


def extract_file_ids(file_paths):
    """
    Extract source file IDs from segment file paths.
    
    Segment paths look like:
      .../processed_audio/20200413_userID_breathing-deep_seg00.wav
      .../processed_audio/20200413_userID_breathing-deep_seg01.wav
    
    We extract the base name without segment index:
      20200413_userID_breathing-deep
    """
    file_ids = []
    for path in file_paths:
        # Get filename without extension
        filename = Path(str(path)).stem
        
        # Remove segment suffix (_seg00, _seg01, etc.)
        # Pattern: remove _seg followed by digits at the end
        file_id = re.sub(r'_seg\d+$', '', filename)
        file_ids.append(file_id)
    
    file_ids = np.array(file_ids)
    
    unique_files = len(np.unique(file_ids))
    print(f"  Unique source files: {unique_files}")
    
    return file_ids


def prepare_dataset(embeddings, labels, file_paths):
    """
    Prepare dataset for per-chunk classification.
    
    Each 2s segment becomes its own training sample.
    
    Returns:
        X: (N, embedding_dim) - features
        y: (N,) - mapped labels
        file_paths: (N,) - for tracking
        file_ids: (N,) - source file ID for grouping
    """
    # Map labels to consistent names
    mapped_labels = np.array([
        LABEL_MAP.get(str(label), str(label)) 
        for label in labels
    ])
    
    # Extract file IDs for grouping
    file_ids = extract_file_ids(file_paths)
    
    print(f"\nDataset Summary:")
    print(f"  Total segments: {len(embeddings)}")
    print(f"  Embedding dimension: {embeddings.shape[1]}")
    print(f"\nClass distribution:")
    unique, counts = np.unique(mapped_labels, return_counts=True)
    for label, count in sorted(zip(unique, counts), key=lambda x: -x[1]):
        pct = 100 * count / len(mapped_labels)
        print(f"  {label}: {count} ({pct:.1f}%)")
    
    return embeddings, mapped_labels, file_paths, file_ids


def split_by_file(X, y, file_paths, file_ids, test_size=0.2, random_state=42):
    """
    Split so all segments from the same file stay together.
    
    This prevents data leakage where segments from the same audio clip
    could end up in both train and test sets.
    
    Args:
        X: Feature matrix
        y: Labels
        file_paths: Full file paths
        file_ids: Source file ID per segment (used for grouping)
        test_size: Fraction for test set
        random_state: Random seed
    """
    print(f"\nSplitting by source file (prevents data leakage)...")
    
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    
    # Get train/test indices
    train_idx, test_idx = next(splitter.split(X, y, groups=file_ids))
    
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    paths_train, paths_test = file_paths[train_idx], file_paths[test_idx]
    
    # Verify no file overlap
    train_file_ids = set(file_ids[train_idx])
    test_file_ids = set(file_ids[test_idx])
    overlap = train_file_ids & test_file_ids
    
    print(f"\nTrain/Test Split (by source file):")
    print(f"  Train: {len(X_train)} segments from {len(train_file_ids)} files")
    print(f"  Test:  {len(X_test)} segments from {len(test_file_ids)} files")
    print(f"  File overlap: {len(overlap)} (should be 0)")
    
    if overlap:
        print(f"  ⚠️ WARNING: {len(overlap)} files appear in both splits!")
    else:
        print(f"  ✅ No data leakage - files are properly separated")
    
    # Show class distribution in each split
    print(f"\nTrain class distribution:")
    for label, count in zip(*np.unique(y_train, return_counts=True)):
        pct = 100 * count / len(y_train)
        print(f"    {label}: {count} ({pct:.1f}%)")
    
    print(f"\nTest class distribution:")
    for label, count in zip(*np.unique(y_test, return_counts=True)):
        pct = 100 * count / len(y_test)
        print(f"    {label}: {count} ({pct:.1f}%)")
    
    return X_train, X_test, y_train, y_test, paths_train, paths_test


def encode_labels(y_train, y_test):
    """
    Encode string labels to integers.
    
    Returns:
        y_train_enc: encoded training labels
        y_test_enc: encoded test labels
        label_encoder: fitted encoder for later use
    """
    label_encoder = LabelEncoder()
    y_train_enc = label_encoder.fit_transform(y_train)
    y_test_enc = label_encoder.transform(y_test)
    
    print(f"\nLabel Encoding:")
    for i, label in enumerate(label_encoder.classes_):
        print(f"  {i}: {label}")
    
    return y_train_enc, y_test_enc, label_encoder


def save_training_data(X_train, X_test, y_train, y_test, label_encoder, 
                       paths_train, paths_test):
    """Save prepared training data to disk."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Save as npz
    output_path = os.path.join(OUTPUT_DIR, "training_data.npz")
    np.savez_compressed(
        output_path,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        classes=label_encoder.classes_,
        paths_train=paths_train,
        paths_test=paths_test
    )
    
    print(f"\n✅ Training data saved to {output_path}")
    print(f"   File size: {os.path.getsize(output_path) / 1024 / 1024:.1f} MB")


def main():
    # Load embeddings
    embeddings, labels, file_paths = load_embeddings()
    
    # Prepare dataset (per-chunk, no averaging!)
    X, y, paths, file_ids = prepare_dataset(embeddings, labels, file_paths)
    
    # Train/test split BY SOURCE FILE (prevents data leakage!)
    X_train, X_test, y_train, y_test, paths_train, paths_test = split_by_file(
        X, y, paths, file_ids
    )
    
    # Encode labels to integers
    y_train_enc, y_test_enc, label_encoder = encode_labels(y_train, y_test)
    
    # Save
    save_training_data(
        X_train, X_test, 
        y_train_enc, y_test_enc, 
        label_encoder,
        paths_train, paths_test
    )
    
    print("\n" + "="*50)
    print("✅ Per-chunk training data prepared!")
    print("   (Split by source file - no data leakage)")
    print("="*50)
    print(f"\nNext steps:")
    print("  1. Train a classifier on the embeddings")
    print("  2. Each 2s segment will get its own prediction")
    print("  3. Aggregate predictions for full audio files")


if __name__ == "__main__":
    main()

