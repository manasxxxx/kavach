import os
import numpy as np
import librosa
import soundfile as sf
import pandas as pd
from tqdm import tqdm

# Configuration
DATASET_CSV = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "dataset.csv"))
OUTPUT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "processed_audio"))
TARGET_SR = 16000  # Target sample rate
SEGMENT_DURATION = 2.0  # seconds
SEGMENT_SAMPLES = int(TARGET_SR * SEGMENT_DURATION)  # 32000 samples

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_and_preprocess_audio(file_path):
    """
    Load audio file, convert to mono, resample to 16kHz.
    
    Returns:
        numpy array of audio samples at 16kHz mono
    """
    try:
        # Load audio file (librosa automatically converts to mono if stereo)
        audio, sr = librosa.load(file_path, sr=TARGET_SR, mono=True)
        return audio
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return None

def segment_audio(audio, segment_samples=SEGMENT_SAMPLES):
    """
    Split or pad audio into 2-second segments (32000 samples).
    
    Args:
        audio: numpy array of audio samples
        segment_samples: number of samples per segment (default 32000)
    
    Returns:
        list of audio segments, each exactly segment_samples long
    """
    segments = []
    
    # If audio is shorter than segment_samples, pad it
    if len(audio) < segment_samples:
        padded = np.zeros(segment_samples)
        padded[:len(audio)] = audio
        segments.append(padded)
    else:
        # Split into segments
        num_segments = len(audio) // segment_samples
        for i in range(num_segments):
            start = i * segment_samples
            end = start + segment_samples
            segments.append(audio[start:end])
        
        # Handle remainder
        remainder = len(audio) % segment_samples
        if remainder > 0:
            # Pad the last segment
            last_segment = np.zeros(segment_samples)
            last_segment[:remainder] = audio[-remainder:]
            segments.append(last_segment)
    
    return segments

def process_dataset():
    """
    Process all audio files in the dataset CSV.
    Creates preprocessed 2-second segments and saves a new manifest.
    """
    # Load dataset manifest
    df = pd.read_csv(DATASET_CSV)
    print(f"Loaded {len(df)} audio files from dataset")
    
    processed_records = []
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing audio"):
        file_path = row['file_path']
        label = row['label']
        
        # Load and preprocess
        audio = load_and_preprocess_audio(file_path)
        if audio is None:
            continue
        
        # Segment into 2-second chunks
        segments = segment_audio(audio)
        
        # Save each segment
        for seg_idx, segment in enumerate(segments):
            # Create output filename
            base_name = os.path.splitext(os.path.basename(file_path))[0]
            output_filename = f"{base_name}_seg{seg_idx:02d}.wav"
            output_path = os.path.join(OUTPUT_DIR, output_filename)
            
            # Save as 16kHz mono WAV
            sf.write(output_path, segment, TARGET_SR)
            
            # Record in manifest
            processed_records.append({
                'file_path': output_path,
                'label': label,
                'original_file': file_path,
                'segment_index': seg_idx
            })
    
    # Save processed manifest
    processed_df = pd.DataFrame(processed_records)
    manifest_path = os.path.join(os.path.dirname(OUTPUT_DIR), "processed_dataset.csv")
    processed_df.to_csv(manifest_path, index=False)
    
    print(f"\nProcessing complete!")
    print(f"Total segments created: {len(processed_records)}")
    print(f"Manifest saved to: {manifest_path}")
    print(f"\nLabel distribution:")
    print(processed_df['label'].value_counts())

if __name__ == "__main__":
    process_dataset()
