"""AV-FDTI-inspired encoder for fixed log-mel audio features."""

import torch
from torch import nn


class AudioFDTIEncoder(nn.Module):
    """Scan across frequency and time with filters spanning the other axis."""

    embedding_dim = 512

    def __init__(self) -> None:
        super().__init__()
        kernels = ((3, 64), (5, 64), (64, 3), (64, 5))
        self.branches = nn.ModuleList(nn.Conv2d(4, 32, kernel) for kernel in kernels)
        self.dropout = nn.Dropout2d(0.3)
        feature_count = 32 * sum(65 - min(kernel) for kernel in kernels)
        self.embedding = nn.Linear(feature_count, self.embedding_dim)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        features = [self.dropout(branch(audio).relu()).flatten(1) for branch in self.branches]
        return self.embedding(torch.cat(features, dim=1))


class AudioFDTIV2Encoder(AudioFDTIEncoder):
    """Restore the reference ReLU after the audio embedding."""

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        return super().forward(audio).relu()
