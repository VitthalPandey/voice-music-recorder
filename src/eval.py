# src/eval.py
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from src.models import AudioEmbeddingNet
from src.datasets import AudioDataset
from tqdm import tqdm
import numpy as np

# Configuration
BATCH_SIZE = 1
MODEL_PATH = "audio_embedding_model.pth"
TEST_FOLDER = "data/test"  # all test audio files here
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Collate function (same as train)
def collate_fn(batch):
    waveforms, paths = zip(*batch)
    processed = []
    for w in waveforms:
        if w.shape[0] > 1:
            w = torch.mean(w, dim=0, keepdim=True)
        if w.shape[1] > 40000:
            w = w[:, :40000]
        elif w.shape[1] < 40000:
            w = F.pad(w, (0, 40000 - w.shape[1]))
        processed.append(w)
    return torch.stack(processed, dim=0), paths

# Compute embeddings
def compute_embeddings(model, loader):
    model.eval()
    embeddings = []
    files = []
    with torch.no_grad():
        for audio, paths in tqdm(loader):
            audio = audio.to(DEVICE)
            emb = model(audio)
            embeddings.append(emb.cpu())
            files.extend(paths)
    embeddings = torch.cat(embeddings, dim=0)
    return embeddings, files

def main():
    # Load dataset
    test_dataset = AudioDataset(TEST_FOLDER)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    # Load model
    model = AudioEmbeddingNet()
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)

    # Compute embeddings
    print(f"Testing on {len(test_dataset)} audio files...")
    test_embs, test_files = compute_embeddings(model, test_loader)

    # Print embeddings shapes
    for f, e in zip(test_files, test_embs):
        print(f"File: {f} | Embedding shape: {e.shape}")

if __name__ == "__main__":
    main()
