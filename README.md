# Voice-Controlled Music Recommendation System

## Installation
pip install -r requirements.txt

## Dataset Setup
Run:
bash data_scripts/download_datasets.sh
python data_scripts/preprocess_data.py

## Training
python code/train.py --config code/config.py

## Inference
python code/infer.py --input "data/test/speech/sample1.wav"

## Model Weights
Trained weights are stored in saved_models/best_model.pth
