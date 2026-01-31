import numpy as np
import librosa
import torch
import torchaudio
from transformers import AutoModel
import torch.nn.functional as F

# Monkeypatch to disable auto-conversion thread which causes 403 errors
try:
    from transformers import safetensors_conversion
    def dummy_auto_conversion(*args, **kwargs):
        pass
    safetensors_conversion.auto_conversion = dummy_auto_conversion
except ImportError:
    pass

print("Loading HeAR model...")

# Load model
# Using the PyTorch version from Hugging Face
model = AutoModel.from_pretrained("google/hear-pytorch", use_safetensors=False)
model.eval()

print("Model loaded.")

# Load audio
audio_path = "sample.wav"
print(f"Loading audio from {audio_path}...")
# HeAR expects 16kHz audio
# librosa loads as (n_samples,) float32
audio_np, sr = librosa.load(audio_path, sr=16000)

# Check if audio is too short, pad it
target_samples = 32000 # 2.0 seconds
if len(audio_np) < target_samples:
    audio_np = np.pad(audio_np, (0, target_samples - len(audio_np)))
# If too long, just take the first chunks for demo, or just first 2s
audio_np = audio_np[:target_samples]

print(f"Audio shape: {audio_np.shape}")

# Preprocessing: Convert to Log-Mel Spectrogram
# Parameters inferred from input shape (192, 128) and common practices
# n_mels=128 (matches width if transposed)
# time_frames=192
n_mels = 128
n_fft = 2048
hop_length = 160 # Approx 32000/192 approx 166. Using 160 gives 201 frames. We will resize.

# Convert to torch tensor
audio_tensor = torch.from_numpy(audio_np).unsqueeze(0) # (1, samples)

mel_spec_transform = torchaudio.transforms.MelSpectrogram(
    sample_rate=16000,
    n_fft=n_fft,
    hop_length=hop_length,
    n_mels=n_mels
)

# Generate spectrogram
mel_spec = mel_spec_transform(audio_tensor) # (1, n_mels, time)

# Convert to log scale (dB)
log_mel_spec = 10.0 * torch.log10(mel_spec + 1e-6) # Add epsilon to avoid log(0)

# Transpose to (time, n_mels) to match ViT expectations if needed
# Model expects (batch, channels, height, width) = (1, 1, 192, 128)
# If shape is (1, 128, 201), we need to correct it.
# Maybe Height=192 is Time? And Width=128 is Freq?
# Let's resize to (192, 128)
# Interpolate expects (batch, channels, spatial_dims)
# Current: (1, 128, 201) -> treat 128 as channels? No.
# ViT treats it as a 1-channel image.
# So we need (1, 1, 192, 128)
# Current log_mel_spec: (1, 128, 201) (Batch, freq, time)

# Unsqueeze channel dim: (1, 1, 128, 201)
input_tensor = log_mel_spec.unsqueeze(1)

# Resize to (192, 128) -> (Height, Width)
# But wait, is Height Time or Freq?
# If we want 192 time steps and 128 freq bins, and input is (1, 1, 128, 201)
# we should transpose to (1, 1, 201, 128) first?
# Or just resize (1, 1, 128, 201) to (1, 1, 128, 192)?
# And then transpose?
# Let's try to match shape (1, 1, 192, 128).
# If encoded as (Time, Freq) -> (192, 128).
# Our spec is (Freq, Time) -> (128, 201).
# Transpose to (Time, Freq) -> (201, 128).
input_tensor = input_tensor.transpose(2, 3) # (1, 1, 201, 128)

# Now resize Time dimension to 192.
# interpolate takes (N, C, H, W). H=201, W=128. Output H=192, W=128.
input_tensor = F.interpolate(input_tensor, size=(192, 128), mode='bilinear', align_corners=False)

print(f"Input tensor shape: {input_tensor.shape}")

# Get embeddings
with torch.no_grad():
    output = model(pixel_values=input_tensor)
    embeddings = output.last_hidden_state

print("Embeddings shape:", embeddings.shape)
print("Embeddings generated successfully.")
