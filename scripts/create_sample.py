import numpy as np
import scipy.io.wavfile as wav

def create_sample_wav(filename="sample.wav", duration=2.0, sr=16000, freq=440.0):
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    # Generate a sine wave
    audio = 0.5 * np.sin(2 * np.pi * freq * t)
    # Convert to 16-bit PCM
    audio_int16 = (audio * 32767).astype(np.int16)
    wav.write(filename, sr, audio_int16)
    print(f"Created {filename} with shape {audio_int16.shape} at {sr}Hz")

if __name__ == "__main__":
    create_sample_wav("d:/Manasvi/Digital Triage/bio_marker/sample.wav")
