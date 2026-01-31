"""
Generate Silence Class - Extract real silence from existing audio clips.

Extracts actual silent segments from existing recordings, which is more 
realistic for training because it captures the actual acoustic environment
and microphone characteristics.

NOTE: The embeddings are already extracted. This script is for regenerating
silence data if needed in the future.
"""

import numpy as np
import librosa
import soundfile as sf
from pathlib import Path
import os

# Paths
AUDIO_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "data", "processed_audio")
)
SILENCE_OUTPUT_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "data", "coswara", "silence_extracted")
)

# Parameters
SAMPLE_RATE = 16000
SEGMENT_DURATION = 2.0  # seconds
SEGMENT_SAMPLES = int(SAMPLE_RATE * SEGMENT_DURATION)  # 32000


def extract_silence_from_clips(audio_dir, output_dir, energy_threshold=0.01, 
                                max_clips=500):
    """
    Scan existing audio files, find segments below energy threshold,
    save them as silence training data.
    
    Args:
        audio_dir: Directory containing audio files
        output_dir: Where to save extracted silence clips
        energy_threshold: RMS threshold below which audio is considered silence
        max_clips: Maximum number of silence clips to extract
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    files_scanned = 0

    print(f"Scanning for silence in {audio_dir}...")
    print(f"Energy threshold: {energy_threshold}")
    
    for wav_file in Path(audio_dir).rglob("*.wav"):
        if count >= max_clips:
            break
            
        try:
            y, sr = librosa.load(wav_file, sr=SAMPLE_RATE, mono=True)
            files_scanned += 1
            
            # Process in 2-second segments
            for i in range(0, len(y) - SEGMENT_SAMPLES, SEGMENT_SAMPLES):
                if count >= max_clips:
                    break
                    
                segment = y[i:i + SEGMENT_SAMPLES]
                rms = np.sqrt(np.mean(segment ** 2))

                if rms < energy_threshold:
                    out_path = output_dir / f"silence_{count:04d}.wav"
                    sf.write(out_path, segment, sr)
                    count += 1
                    
                    if count % 50 == 0:
                        print(f"  Extracted {count} silence segments...")
                        
        except Exception as e:
            print(f"Error processing {wav_file}: {e}")
            continue

    print(f"\nScanned {files_scanned} files")
    print(f"Extracted {count} silence segments to {output_dir}")
    return count


def analyze_silence_distribution(audio_dir, num_samples=100):
    """
    Analyze RMS energy distribution across audio files to help
    determine appropriate silence threshold.
    """
    print(f"Analyzing energy distribution across {num_samples} samples...")
    
    rms_values = []
    files = list(Path(audio_dir).rglob("*.wav"))[:num_samples]
    
    for wav_file in files:
        try:
            y, sr = librosa.load(wav_file, sr=SAMPLE_RATE, mono=True)
            rms = np.sqrt(np.mean(y ** 2))
            rms_values.append(rms)
        except:
            continue
    
    rms_values = np.array(rms_values)
    
    print(f"\nRMS Energy Statistics:")
    print(f"  Min: {rms_values.min():.4f}")
    print(f"  Max: {rms_values.max():.4f}")
    print(f"  Mean: {rms_values.mean():.4f}")
    print(f"  Median: {np.median(rms_values):.4f}")
    print(f"  10th percentile: {np.percentile(rms_values, 10):.4f}")
    print(f"\nSuggested threshold: {np.percentile(rms_values, 10):.4f} (10th percentile)")
    
    return rms_values


def main():
    print("="*50)
    print("REAL SILENCE EXTRACTOR")
    print("="*50)
    
    # First, analyze the data to find good threshold
    print("\n[Step 1] Analyzing audio energy distribution...")
    rms_values = analyze_silence_distribution(AUDIO_DIR, num_samples=200)
    
    # Use 10th percentile as threshold
    threshold = np.percentile(rms_values, 10)
    
    # Extract real silence only
    print(f"\n[Step 2] Extracting real silence (threshold: {threshold:.4f})...")
    extracted_count = extract_silence_from_clips(
        AUDIO_DIR, 
        SILENCE_OUTPUT_DIR, 
        energy_threshold=threshold,
        max_clips=500
    )
    
    print("\n" + "="*50)
    print(f"Done! Extracted {extracted_count} real silence clips.")
    print("="*50)
    print("\nNOTE: If you need to add these to training data, run:")
    print("  1. preprocess_audio.py on the new silence clips")
    print("  2. extract_embeddings.py to get HeAR embeddings")
    print("  3. prepare_training_data.py to update training set")


if __name__ == "__main__":
    main()

