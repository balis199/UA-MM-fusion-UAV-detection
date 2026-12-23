"""AV-DTEC-inspired encoder for fixed log-mel audio features."""

import torch
from torch import nn
from torch.nn import functional as F


class _SelectiveScan(nn.Module):
    """Diagonal state-space recurrence with input-dependent steps and decay."""

    def __init__(self, width: int, state_dim: int) -> None:
        super().__init__()
        self.width = width
        self.state_dim = state_dim
        self.step_proj = nn.Linear(width, width)
        self.decay_proj = nn.Linear(width, width)
        self.input_proj = nn.Linear(width, width * state_dim, bias=False)
        self.output_proj = nn.Linear(width * state_dim, width, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        batch_size, token_count, width = tokens.shape
        steps = F.softplus(self.step_proj(tokens))
        decays = -F.softplus(self.decay_proj(tokens))
        drives = self.input_proj(tokens).reshape(batch_size, token_count, width, self.state_dim)
        state = tokens.new_zeros(batch_size, width, self.state_dim)
        outputs = []
        for index in range(token_count):
            step = steps[:, index]
            retention = torch.exp((decays[:, index] * step).unsqueeze(-1))
            state = retention * state + step.unsqueeze(-1) * drives[:, index]
            outputs.append(self.output_proj(state.flatten(start_dim=1)))
        return torch.stack(outputs, dim=1)


class AudioDTECEncoder(nn.Module):
    """Encode `[batch, 4, 224, 16]` log-mel features without a task head."""

    def __init__(self) -> None:
        super().__init__()
        self.embedding_dim = 64
        width = self.embedding_dim
        self.time_proj = nn.Linear(4 * 16, width)
        self.frequency_proj = nn.Linear(4 * 16, width)
        self.time_scan = _SelectiveScan(width, state_dim=8)
        self.frequency_scan = _SelectiveScan(width, state_dim=8)
        self.time_norm = nn.LayerNorm(width)
        self.frequency_norm = nn.LayerNorm(width)
        self.time_attention = nn.MultiheadAttention(width, num_heads=4, batch_first=True)
        self.frequency_attention = nn.MultiheadAttention(width, num_heads=4, batch_first=True)
        self.time_cross_norm = nn.LayerNorm(width)
        self.frequency_cross_norm = nn.LayerNorm(width)
        self.embedding = nn.Linear(2 * width, self.embedding_dim)

    def _tokenize(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if features.ndim != 4 or features.shape[1:] != (4, 224, 16):
            raise ValueError(
                f"expected features with shape [B, 4, 224, 16], got {tuple(features.shape)}"
            )
        pooled = F.adaptive_avg_pool2d(features, output_size=(16, 16))
        time_tokens = pooled.permute(0, 3, 1, 2).flatten(start_dim=2)
        frequency_tokens = pooled.permute(0, 2, 1, 3).flatten(start_dim=2)
        return time_tokens, frequency_tokens

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        time_tokens, frequency_tokens = self._tokenize(features)
        time = self.time_proj(time_tokens)
        frequency = self.frequency_proj(frequency_tokens)
        time = self.time_norm(time + self.time_scan(time))
        frequency = self.frequency_norm(frequency + self.frequency_scan(frequency))

        time_update = self.time_attention(time, frequency, frequency, need_weights=False)[0]
        frequency_update = self.frequency_attention(frequency, time, time, need_weights=False)[0]
        time = self.time_cross_norm(time + time_update)
        frequency = self.frequency_cross_norm(frequency + frequency_update)
        pooled = torch.cat((time.mean(dim=1), frequency.mean(dim=1)), dim=-1)
        return self.embedding(pooled)
