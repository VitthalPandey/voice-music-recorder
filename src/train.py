# src/train.py
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchaudio
from src.datasets import AudioDataset
from src.models import AudioEmbeddingNet
from src.losses import cosine_loss

# Configuration
class Config:
    MUSIC_FOLDER = "data/train/music"
    SPEECH_FOLDER = "data/train/speech"
    BATCH_SIZE = 2
    EMBEDDING_DIM = 128
    SAMPLE_RATE = 16000
    MAX_LENGTH = 40000  # max samples per audio
    MODEL_SAVE_DIR = "saved_models"
    MODEL_SAVE_PATH = os.path.join(MODEL_SAVE_DIR, "best_model.pth")

# Fix backend warning
torchaudio.set_audio_backend("soundfile")

# Collate function to pad/truncate waveforms to MAX_LENGTH
def collate_fn(batch):
    waveforms, paths = zip(*batch)
    processed = []
    for w in waveforms:
        if w.shape[0] > 1:
            w = torch.mean(w, dim=0, keepdim=True)
        if w.shape[1] > Config.MAX_LENGTH:
            w = w[:, :Config.MAX_LENGTH]
        elif w.shape[1] < Config.MAX_LENGTH:
            pad = Config.MAX_LENGTH - w.shape[1]
            w = F.pad(w, (0, pad))
        processed.append(w)
    return torch.stack(processed, dim=0), paths

# Training function
def train():
    # Make sure save folder exists
    os.makedirs(Config.MODEL_SAVE_DIR, exist_ok=True)

    # Load datasets
    music_dataset = AudioDataset(Config.MUSIC_FOLDER)
    speech_dataset = AudioDataset(Config.SPEECH_FOLDER)

    if len(music_dataset) == 0 or len(speech_dataset) == 0:
        print("ERROR: Training datasets are empty!")
        return

    music_loader = DataLoader(
        music_dataset, batch_size=Config.BATCH_SIZE,
        shuffle=True, drop_last=True, collate_fn=collate_fn
    )
    speech_loader = DataLoader(
        speech_dataset, batch_size=Config.BATCH_SIZE,
        shuffle=True, drop_last=True, collate_fn=collate_fn
    )

    # Initialize model
    model = AudioEmbeddingNet()
    model.train()

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # Training loop
    for (music, _), (speech, _) in zip(music_loader, speech_loader):
        optimizer.zero_grad()
        music_emb = model(music)
        speech_emb = model(speech)
        loss = cosine_loss(music_emb, speech_emb)
        loss.backward()
        optimizer.step()
        print(f"Loss: {loss.item():.4f}")

    # Save model after training
    torch.save(model.state_dict(), Config.MODEL_SAVE_PATH)
    print(f"Model successfully saved to {Config.MODEL_SAVE_PATH}")

if __name__ == "__main__":
    train()
