import os
import numpy as np
import pandas as pd
import torch
import torchaudio
import torch.nn.functional as F
import librosa
from tqdm import tqdm
from transformers import AutoModel

# Monkeypatch to disable auto-conversion thread which causes 403 errors
try:
    from transformers import safetensors_conversion
    def dummy_auto_conversion(*args, **kwargs):
        pass
    safetensors_conversion.auto_conversion = dummy_auto_conversion
except ImportError:
    pass

# Configuration
PROCESSED_CSV = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "processed_dataset.csv"))
OUTPUT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "embeddings"))
EMBEDDINGS_NPZ = os.path.join(OUTPUT_DIR, "hear_embeddings.npz")
EMBEDDINGS_CSV = os.path.join(OUTPUT_DIR, "embeddings_manifest.csv")

TARGET_SR = 16000
SEGMENT_DURATION = 2.0
TARGET_SAMPLES = int(TARGET_SR * SEGMENT_DURATION)  # 32000

# Mel spectrogram parameters
N_MELS = 128
N_FFT = 2048
HOP_LENGTH = 160

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_hear_model():
    """Load the HeAR PyTorch model from Hugging Face."""
    print("Loading HeAR model from Hugging Face...")
    model = AutoModel.from_pretrained("google/hear-pytorch", use_safetensors=False)
    model.eval()
    
    # Move to GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"HeAR model loaded successfully on {device}.")
    return model, device

def audio_to_mel_spectrogram(audio_np):
    """
    Convert audio waveform to log-Mel spectrogram.
    
    Args:
        audio_np: Audio waveform as numpy array (samples,)
    
    Returns:
        Log-Mel spectrogram tensor (1, 1, 192, 128)
    """
    # Convert to torch tensor
    audio_tensor = torch.from_numpy(audio_np).unsqueeze(0)  # (1, samples)
    
    # Generate Mel spectrogram
    mel_spec_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=TARGET_SR,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS
    )
    
    mel_spec = mel_spec_transform(audio_tensor)  # (1, n_mels, time)
    
    # Convert to log scale (dB)
    log_mel_spec = 10.0 * torch.log10(mel_spec + 1e-6)
    
    # Add channel dimension and transpose
    input_tensor = log_mel_spec.unsqueeze(1)  # (1, 1, 128, time)
    input_tensor = input_tensor.transpose(2, 3)  # (1, 1, time, 128)
    
    # Resize to (192, 128)
    input_tensor = F.interpolate(input_tensor, size=(192, 128), mode='bilinear', align_corners=False)
    
    return input_tensor

def preprocess_audio_for_hear(audio_path):
    """
    Load and preprocess audio for HeAR model.
    
    Args:
        audio_path: Path to audio file
    
    Returns:
        Audio waveform as numpy array
    """
    # Load audio (already preprocessed to 16kHz mono, 2 seconds)
    audio, sr = librosa.load(audio_path, sr=TARGET_SR, mono=True)
    
    # Ensure exactly 2 seconds (32000 samples)
    if len(audio) < TARGET_SAMPLES:
        # Pad if shorter
        audio = np.pad(audio, (0, TARGET_SAMPLES - len(audio)), mode='constant')
    elif len(audio) > TARGET_SAMPLES:
        # Truncate if longer
        audio = audio[:TARGET_SAMPLES]
    
    return audio

def extract_embeddings_batch(model, audio_batch, device):
    """
    Extract HeAR embeddings for a batch of audio samples.
    
    Args:
        model: HeAR PyTorch model
        audio_batch: Batch of audio waveforms (batch_size, samples)
        device: torch device
    
    Returns:
        Embeddings array (batch_size, embedding_dim)
    """
    # Convert each audio to mel spectrogram
    mel_specs = []
    for audio in audio_batch:
        mel_spec = audio_to_mel_spectrogram(audio)
        mel_specs.append(mel_spec)
    
    # Stack into batch
    batch_tensor = torch.cat(mel_specs, dim=0).to(device)  # (batch_size, 1, 192, 128)
    
    # Get embeddings from model
    with torch.no_grad():
        output = model(pixel_values=batch_tensor)
        embeddings = output.last_hidden_state  # (batch_size, time_frames, embedding_dim)
        
        # Mean pooling across time dimension to get single vector per audio
        embeddings_pooled = embeddings.mean(dim=1)  # (batch_size, embedding_dim)
    
    return embeddings_pooled.cpu().numpy()

def extract_all_embeddings(batch_size=16):
    """
    Extract HeAR embeddings for all preprocessed audio segments.
    
    Args:
        batch_size: Number of audio files to process at once
    """
    # Load dataset manifest
    df = pd.read_csv(PROCESSED_CSV)
    print(f"Loaded {len(df)} audio segments from manifest")
    
    # Load HeAR model
    model, device = load_hear_model()
    
    # Storage for embeddings and metadata
    all_embeddings = []
    all_labels = []
    all_file_paths = []
    
    # Process in batches
    num_batches = (len(df) + batch_size - 1) // batch_size
    
    print(f"Extracting embeddings in {num_batches} batches of size {batch_size}...")
    
    for batch_idx in tqdm(range(num_batches), desc="Processing batches"):
        start_idx = batch_idx * batch_size
        end_idx = min(start_idx + batch_size, len(df))
        batch_df = df.iloc[start_idx:end_idx]
        
        # Load audio batch
        audio_batch = []
        batch_labels = []
        batch_paths = []
        
        for _, row in batch_df.iterrows():
            try:
                audio = preprocess_audio_for_hear(row['file_path'])
                audio_batch.append(audio)
                batch_labels.append(row['label'])
                batch_paths.append(row['file_path'])
            except Exception as e:
                print(f"\nError loading {row['file_path']}: {e}")
                # Skip this file
                continue
        
        if len(audio_batch) == 0:
            continue
        
        # Convert to numpy array
        audio_batch = np.array(audio_batch)
        
        # Extract embeddings
        try:
            embeddings = extract_embeddings_batch(model, audio_batch, device)
            all_embeddings.append(embeddings)
            all_labels.extend(batch_labels)
            all_file_paths.extend(batch_paths)
        except Exception as e:
            print(f"\nError extracting embeddings for batch {batch_idx}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Concatenate all embeddings
    all_embeddings = np.vstack(all_embeddings)
    
    print(f"\nExtraction complete!")
    print(f"Embeddings shape: {all_embeddings.shape}")
    print(f"Labels: {len(all_labels)}")
    
    # Save embeddings as compressed numpy file
    print(f"Saving embeddings to {EMBEDDINGS_NPZ}...")
    np.savez_compressed(
        EMBEDDINGS_NPZ,
        embeddings=all_embeddings,
        labels=np.array(all_labels),
        file_paths=np.array(all_file_paths)
    )
    
    # Create manifest CSV
    manifest_df = pd.DataFrame({
        'file_path': all_file_paths,
        'label': all_labels,
        'embedding_index': range(len(all_labels))
    })
    manifest_df.to_csv(EMBEDDINGS_CSV, index=False)
    print(f"Manifest saved to {EMBEDDINGS_CSV}")
    
    # Print label distribution
    print("\nLabel distribution:")
    print(pd.Series(all_labels).value_counts())
    
    return all_embeddings, all_labels

if __name__ == "__main__":
    embeddings, labels = extract_all_embeddings(batch_size=16)
    print(f"\nDone! Extracted {len(embeddings)} embeddings of dimension {embeddings.shape[1]}")
