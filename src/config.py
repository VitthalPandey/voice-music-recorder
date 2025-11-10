import os

class Config:
    SAMPLE_RATE = 16000
    N_MELS = 64
    EMBEDDING_DIM = 128
    BATCH_SIZE = 8
    NUM_EPOCHS = 5
    LEARNING_RATE = 1e-3

    DATA_DIR = "data"
    TRAIN_MUSIC_DIR = os.path.join(DATA_DIR, "train/music")
    TRAIN_SPEECH_DIR = os.path.join(DATA_DIR, "train/speech")
    TEST_DIR = os.path.join(DATA_DIR, "test")

    MODEL_SAVE_PATH = "saved_models/best_model.pth"
