import torch
from transformers import AutoModel

print("Loading model...")
model = AutoModel.from_pretrained("google/hear-pytorch")
model.eval()

shapes_to_test = [
    (1, 1, 128, 192), # n_mels=128, time=192
    (1, 1, 192, 128), # n_mels=192, time=128 
    (1, 1, 64, 96),   # Half size
    (1, 1, 1024, 128) # Random guess
]

for shape in shapes_to_test:
    print(f"Testing shape: {shape}")
    try:
        input_tensor = torch.randn(shape)
        with torch.no_grad():
            output = model(pixel_values=input_tensor) # Explicitly use pixel_values
        print(f"SUCCESS with shape {shape}")
        print(f"Output shape: {output.last_hidden_state.shape}")
        break
    except Exception as e:
        print(f"FAILED with shape {shape}: {e}")
