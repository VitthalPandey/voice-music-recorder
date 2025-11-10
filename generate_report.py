# generate_report.py
import os
import torch

# Paths
REPORT_PATH = "report/project_report.md"
TEST_FOLDER = "data/test"

# Create report folder if not exists
os.makedirs("report", exist_ok=True)

# Load model info
MODEL_PATH = "saved_models/best_model.pth"
if os.path.exists(MODEL_PATH):
    model_size = os.path.getsize(MODEL_PATH) / 1024  # KB
else:
    model_size = "Not available"

# Count test files
test_files = [f for f in os.listdir(TEST_FOLDER) if f.endswith(".wav")]

# Write report
with open(REPORT_PATH, "w") as f:
    f.write("# Audio Recommendation Project Report\n\n")
    f.write("## Project Overview\n")
    f.write("This project trains a neural network to generate embeddings for music and speech audio files and recommends the most similar music tracks for a given speech query.\n\n")

    f.write("## Dataset\n")
    f.write(f"- Training Music Folder: data/train/music\n")
    f.write(f"- Training Speech Folder: data/train/speech\n")
    f.write(f"- Test Folder: {TEST_FOLDER}\n")
    f.write(f"- Number of test audio files: {len(test_files)}\n\n")

    f.write("## Model\n")
    f.write(f"- Model architecture: AudioEmbeddingNet\n")
    f.write(f"- Embedding dimension: 128\n")
    f.write(f"- Saved model: {MODEL_PATH} ({model_size} KB)\n\n")

    f.write("## Training\n")
    f.write("- Optimizer: Adam\n")
    f.write("- Loss function: Cosine similarity loss\n")
    f.write("- Batch size: 2\n")
    f.write("- Number of epochs: (as used during training)\n\n")

    f.write("## Testing / Recommendations\n")
    f.write("Sample embeddings and recommendations can be obtained using `src.eval.py` and `src.infer.py`.\n")
    for file in test_files[:5]:  # just show first 5
        f.write(f"- Test file: {file}\n")

    f.write("\n## Notes\n")
    f.write("- All audio files are preprocessed to a fixed length of 40000 samples.\n")
    f.write("- Recommendations are based on cosine similarity of embeddings.\n")

print(f"Report generated at {REPORT_PATH}")
