import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_LENGTH = 40000  # adjust based on your audio
# default embedding_dim can be overridden
class AudioEmbeddingNet(nn.Module):
    def __init__(self, embedding_dim=128):
        super(AudioEmbeddingNet, self).__init__()
        self.embedding_dim = embedding_dim
        self.fc = nn.Sequential(
            nn.Linear(MAX_LENGTH, 1024),
            nn.ReLU(),
            nn.Linear(1024, self.embedding_dim)
        )

    def forward(self, x):
        # flatten waveform
        x = x.view(x.size(0), -1)

        # pad or truncate
        if x.size(1) < MAX_LENGTH:
            x = F.pad(x, (0, MAX_LENGTH - x.size(1)))
        elif x.size(1) > MAX_LENGTH:
            x = x[:, :MAX_LENGTH]

        x = self.fc(x)
        return x
