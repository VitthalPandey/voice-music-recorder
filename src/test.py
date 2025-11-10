# src/test.py
import torch
import torch.nn.functional as F
from src.models import AudioEmbeddingNet
from src.datasets import AudioDataset
from torch.utils.data import DataLoader

# Configuration
BATCH_SIZE = 1
EMBEDDING_DIM = 128
MODEL_PATH = "audio_embedding_model.pth"
TEST_FOLDER = "data/test"  # your test audio folder

# Load dataset
test_dataset = AudioDataset(TEST_FOLDER)
if len(test_dataset) == 0:
    print(f"No .wav files found in {TEST_FOLDER}")
    exit(1)

test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# Load model
model = AudioEmbeddingNet()
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()

print(f"Testing on {len(test_dataset)} audio files...")

# Evaluate
with torch.no_grad():
    for i, (audio, paths) in enumerate(test_loader):
        emb = model(audio)
        for j, p in enumerate(paths):
            print(f"File: {p} | Embedding shape: {emb[j].shape}")
