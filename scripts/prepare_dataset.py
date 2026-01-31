import os
import glob
import shutil
import tarfile
import pandas as pd
import numpy as np
import scipy.io.wavfile as wav
from tqdm import tqdm
import subprocess

# Configuration
DATA_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
COSWARA_ROOT = os.path.join(DATA_ROOT, "coswara")
PROCESSED_ROOT = os.path.join(DATA_ROOT, "coswara_processed") # Organizing properly
OUTPUT_CSV = os.path.join(DATA_ROOT, "dataset.csv")

# Mappings
# Source Filename -> (Target Folder, Target Label)
FILE_MAPPING = {
    "breathing-deep.wav":    ("breathing_deep",    "breathing_normal"),
    "breathing-shallow.wav": ("breathing_shallow", "breathing_distress"),
    "cough-heavy.wav":       ("cough_deep",        "cough_deep"),
    "cough-shallow.wav":     ("cough_shallow",     "cough_shallow"),
}

# Ensure target directories exist
for folder, _ in FILE_MAPPING.values():
    os.makedirs(os.path.join(COSWARA_ROOT, folder), exist_ok=True)
os.makedirs(os.path.join(COSWARA_ROOT, "silence"), exist_ok=True)

def combine_and_extract():
    """Combines split tar.gz files and extracts them."""
    print("Step 1: extracting data...")
    date_folders = [f for f in os.listdir(COSWARA_ROOT) if os.path.isdir(os.path.join(COSWARA_ROOT, f)) and f.startswith("20")]
    
    for date_folder in tqdm(date_folders, desc="Processing folders"):
        full_path = os.path.join(COSWARA_ROOT, date_folder)
        # Find all parts
        parts = sorted(glob.glob(os.path.join(full_path, "*.tar.gz.*")))
        if not parts:
            continue
            
        # Output tar file
        combined_tar_path = os.path.join(full_path, "combined.tar.gz")
        
        # Combine
        # Using cat command via subprocess might be faster/easier if on unix, but this is windows python.
        # We will read and write blocks.
        if not os.path.exists(combined_tar_path):
            with open(combined_tar_path, 'wb') as outfile:
                for part in parts:
                    with open(part, 'rb') as infile:
                        shutil.copyfileobj(infile, outfile)
        
        # Extract
        try:
            with tarfile.open(combined_tar_path, "r:gz") as tar:
                tar.extractall(path=full_path)
        except Exception as e:
            print(f"Error extracting {combined_tar_path}: {e}")
        
        # Cleanup combined file to save space? keeping it for now just in case.
        # os.remove(combined_tar_path)

def organize_dataset():
    """Moves specific files to their class folders."""
    print("Step 2: Organizing dataset...")
    
    # We essentially walk through all extracted folders looking for the wav files
    # The structure after extract is usually: data/coswara/YYYYMMDD/ID/filename.wav
    
    records = []
    
    # Walk through all directories inside coswara root
    # We exclude the target folders themselves to avoid recursion if run multiple times
    target_folders = set([v[0] for v in FILE_MAPPING.values()] + ["silence"])
    
    for root, dirs, files in os.walk(COSWARA_ROOT):
        # Skip target folders
        if os.path.basename(root) in target_folders:
            continue
            
        for file in files:
            if file in FILE_MAPPING:
                target_folder, label = FILE_MAPPING[file]
                source_path = os.path.join(root, file)
                
                # We need a unique name to avoid overwriting. Use parent folder ID.
                # structure: .../20200413/ID_USER/breathing-deep.wav
                user_id = os.path.basename(root)
                date_str = os.path.basename(os.path.dirname(root))
                # Fallback if structure is different
                if not user_id.startswith("20"): # Simple check, ID is usually a uuid
                   unique_name = f"{date_str}_{user_id}_{file}"
                else:
                   unique_name = f"{user_id}_{file}"
                   
                target_path = os.path.join(COSWARA_ROOT, target_folder, unique_name)
                
                # Copy file
                shutil.copy2(source_path, target_path)
                
                records.append({
                    "file_path": target_path,
                    "label": label
                })
                
    return records

def generate_silence(num_samples=200):
    """Generates synthetic silence/noise."""
    print("Step 3: Generating silence...")
    records = []
    silence_dir = os.path.join(COSWARA_ROOT, "silence")
    sr = 16000
    duration = 2.0
    
    for i in range(num_samples):
        # Generate Gaussian noise (simulate quiet room hiss) rather than pure zeros
        noise_level = 0.005
        audio = np.random.normal(0, noise_level, int(sr * duration))
        
        filename = f"silence_{i:04d}.wav"
        target_path = os.path.join(silence_dir, filename)
        
        # Convert to int16
        audio_int16 = (audio * 32767).astype(np.int16)
        wav.write(target_path, sr, audio_int16)
        
        records.append({
            "file_path": target_path,
            "label": "silence"
        })
    return records

def main():
    combine_and_extract()
    data_records = organize_dataset()
    silence_records = generate_silence()
    
    all_records = data_records + silence_records
    df = pd.DataFrame(all_records)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Dataset prepared! Manifest saved to {OUTPUT_CSV}")
    print(df["label"].value_counts())

if __name__ == "__main__":
    main()
