# src/infer.py
import torch
import torch.nn.functional as F
from src.datasets import AudioDataset
from src.models import AudioEmbeddingNet
from src.config import Config

def recommend():
    # Load model
    model = AudioEmbeddingNet(Config.EMBEDDING_DIM)
    model.load_state_dict(torch.load(Config.MODEL_SAVE_PATH, map_location="cpu"))
    model.eval()

    # Load all test audio files from single folder
    test_ds = AudioDataset(Config.TEST_DIR)

    print("Generating embeddings...")
    test_embs = []
    with torch.no_grad():
        for audio, path in test_ds:
            emb = model(audio.unsqueeze(0))  # (1, embedding_dim)
            test_embs.append((path, emb.squeeze(0)))

    # Split into speech and music based on filename convention
    speech_embs = [(p, e) for p, e in test_embs if "speech" in p.lower()]
    music_embs = [(p, e) for p, e in test_embs if "music" in p.lower()]

    if not speech_embs:
        print("⚠️ No speech files found. Make sure speech files contain 'speech' in their filenames.")
        return
    if not music_embs:
        print("⚠️ No music files found. Make sure music files contain 'music' in their filenames.")
        return

    # Compute top-3 recommendations for each speech query
    print("\nFinding top-3 music recommendations for each speech query...")
    for s_path, s_emb in speech_embs:
        sims = []
        for m_path, m_emb in music_embs:
            sim = F.cosine_similarity(s_emb, m_emb, dim=0).item()
            sims.append((m_path, sim))
        top = sorted(sims, key=lambda x: x[1], reverse=True)[:3]
        print(f"\n🎤 Query: {s_path}")
        for t in top:
            print(f"   🎵 Recommended: {t[0]} (score: {t[1]:.3f})")

if __name__ == "__main__":
    recommend()
