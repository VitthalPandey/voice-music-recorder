import os
import torch
import torchaudio
from torch.utils.data import Dataset

class AudioDataset(Dataset):
    def __init__(self, folder, transform=None, max_length=40000):
        self.files = [os.path.join(folder, f) for f in os.listdir(folder) if f.endswith('.wav')]
        self.transform = transform
        self.max_length = max_length

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file_path = self.files[idx]
        waveform, sr = torchaudio.load(file_path)

        # Convert to mono
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        elif waveform.shape[0] == 0:
            waveform = torch.zeros(1, self.max_length)

        # Pad or truncate to fixed length
        if waveform.shape[1] > self.max_length:
            waveform = waveform[:, :self.max_length]
        else:
            pad_size = self.max_length - waveform.shape[1]
            waveform = torch.nn.functional.pad(waveform, (0, pad_size))

        if self.transform:
            waveform = self.transform(waveform)

        return waveform, file_path
