"""A small log-mel classifier. Class order is fake, real, like the original."""
import torch
from torch import nn
from torchaudio import transforms as T

from .audio import RATE

SECONDS = 2
mel = T.MelSpectrogram(sample_rate=RATE, n_fft=512, win_length=400,
                       hop_length=160, n_mels=64, f_min=40, f_max=7600)


def features(waves):
    # Relative power removes the effect of recording gain. Floor at -80 dB.
    power = mel(waves)
    normalized = power / power.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-10)
    return ((normalized.clamp_min(1e-8).log10() + 4) / 2).unsqueeze(1)


class CompactCNN(nn.Module):
    def __init__(self):
        super().__init__()
        blocks = []
        channels = 1
        for width in (16, 32, 64, 96):
            blocks.extend([
                nn.Conv2d(channels, width, 3, padding=1, bias=False),
                nn.BatchNorm2d(width), nn.SiLU(),
                nn.MaxPool2d(2),
            ])
            channels = width
        self.encoder = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.Dropout(0.25), nn.Linear(96 * 4 * 2, 2))

    def forward(self, x):
        encoded = self.encoder(x)
        pooled = torch.cat([encoded.mean(-1), encoded.std(-1)], dim=1)
        return self.head(pooled.flatten(1))
