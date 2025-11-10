# Audio Recommendation Project Report

## Project Overview
This project trains a neural network to generate embeddings for music and speech audio files and recommends the most similar music tracks for a given speech query.

## Dataset
- Training Music Folder: data/train/music
- Training Speech Folder: data/train/speech
- Test Folder: data/test
- Number of test audio files: 6

## Model
- Model architecture: AudioEmbeddingNet
- Embedding dimension: 128
- Saved model: saved_models/best_model.pth (160518.6015625 KB)

## Training
- Optimizer: Adam
- Loss function: Cosine similarity loss
- Batch size: 2
- Number of epochs: (as used during training)

## Testing / Recommendations
Sample embeddings and recommendations can be obtained using `src.eval.py` and `src.infer.py`.
- Test file: speech_play_song.wav
- Test file: speech_skip.wav
- Test file: synth_music_1.wav
- Test file: synth_music_2.wav
- Test file: synth_music_3.wav

## Notes
- All audio files are preprocessed to a fixed length of 40000 samples.
- Recommendations are based on cosine similarity of embeddings.
