"""Audio-only TAME encoder for fixed log-mel features.

Upstream design: AmazingDay1/TAME commit
7c8b28ac8d5cc54787bf43482b199b98ef6f1e5f, model/model.py and model/mamba.py.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


class _DropPath(nn.Module):
    def __init__(self, probability: float) -> None:
        super().__init__()
        self.probability = probability

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if self.probability == 0.0 or not self.training:
            return features
        keep_probability = 1.0 - self.probability
        shape = (features.shape[0],) + (1,) * (features.ndim - 1)
        mask = features.new_empty(shape).bernoulli_(keep_probability)
        return features * mask / keep_probability


class _TameScan(nn.Module):
    """Mamba v1 diagonal recurrence with explicit token and state indices."""

    def __init__(self, width: int, state_dim: int, step_rank: int) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.step_rank = step_rank
        self.input_proj = nn.Linear(width, step_rank + 2 * state_dim, bias=False)
        self.step_proj = nn.Linear(step_rank, width)
        step_init_std = step_rank**-0.5
        nn.init.uniform_(self.step_proj.weight, -step_init_std, step_init_std)
        steps = torch.exp(
            torch.rand(width) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
        ).clamp(min=0.0001)
        inverse_steps = steps + torch.log(-torch.expm1(-steps))
        with torch.no_grad():
            self.step_proj.bias.copy_(inverse_steps)
        states = torch.arange(1, state_dim + 1, dtype=torch.float32).repeat(width, 1)
        self.log_decay = nn.Parameter(states.log())
        self.skip = nn.Parameter(torch.ones(width))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        batch_size, width, token_count = inputs.shape
        projected = self.input_proj(inputs.transpose(1, 2))
        step_low, input_state, output_state = projected.split(
            [self.step_rank, self.state_dim, self.state_dim], dim=-1
        )
        steps = F.softplus(self.step_proj(step_low)).transpose(1, 2).float()
        input_state = input_state.transpose(1, 2).float()
        output_state = output_state.transpose(1, 2).float()
        values = inputs.float()
        decay = -self.log_decay.float().exp()
        state = values.new_zeros(batch_size, width, self.state_dim)
        outputs = []
        for index in range(token_count):
            step = steps[:, :, index].unsqueeze(-1)
            state = torch.exp(step * decay) * state + step * input_state[:, :, index].unsqueeze(
                1
            ) * values[:, :, index].unsqueeze(-1)
            read = (state * output_state[:, :, index].unsqueeze(1)).sum(dim=-1)
            outputs.append(read + self.skip.float() * values[:, :, index])
        return torch.stack(outputs, dim=-1).transpose(1, 2).to(inputs.dtype)


class _TameBlock(nn.Module):
    def __init__(self, drop_path_rate: float) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(192, eps=1e-5)
        self.drop_path = _DropPath(drop_path_rate)
        self.in_proj = nn.Linear(192, 768, bias=False)
        self.conv = nn.Conv1d(384, 384, kernel_size=3, padding=1, groups=384)
        self.scan = _TameScan(width=384, state_dim=16, step_rank=12)
        self.scan_norm = nn.LayerNorm(384)
        self.out_proj = nn.Linear(384, 192, bias=False)

    def forward(
        self, tokens: torch.Tensor, residual: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        input_dtype = tokens.dtype
        residual = tokens.float() if residual is None else residual + self.drop_path(tokens).float()
        normalized = self.norm(residual).to(input_dtype)
        content, gate = self.in_proj(normalized).chunk(2, dim=-1)
        content = F.silu(self.conv(content.transpose(1, 2)))
        content = self.scan_norm(self.scan(content))
        return self.out_proj(content * F.silu(gate)), residual


class _CrossAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(192)
        self.attention = nn.MultiheadAttention(192, num_heads=6, dropout=0.1, batch_first=True)
        self.output_dropout = nn.Dropout(0.1)

    def forward(self, query: torch.Tensor, key_value: torch.Tensor) -> torch.Tensor:
        normalized_query = self.norm(query)
        normalized_key_value = self.norm(key_value)
        update = self.attention(
            normalized_query,
            normalized_key_value,
            normalized_key_value,
            need_weights=False,
        )[0]
        return query + self.output_dropout(update)


class AudioTAMEEncoder(nn.Module):
    """Encode `[batch, 4, 224, 16]` log-mel features into one 192D vector."""

    embedding_dim = 192

    def __init__(self) -> None:
        super().__init__()
        width = self.embedding_dim
        self.time_patch = nn.Conv2d(4, width, kernel_size=(14, 16), stride=(14, 1))
        self.frequency_patch = nn.Conv2d(4, width, kernel_size=(224, 1), stride=(1, 1))
        self.time_summary = nn.Parameter(torch.empty(1, 1, width))
        self.frequency_summary = nn.Parameter(torch.empty(1, 1, width))
        self.time_position = nn.Parameter(torch.empty(1, 17, width))
        self.frequency_position = nn.Parameter(torch.empty(1, 17, width))
        drop_rates = [0.0] + [index * 0.1 / 11 for index in range(11)]
        self.time_blocks = nn.ModuleList(_TameBlock(rate) for rate in drop_rates)
        self.frequency_blocks = nn.ModuleList(_TameBlock(rate) for rate in drop_rates)
        self.time_attention = _CrossAttention()
        self.fusion_attention = _CrossAttention()
        for parameter in (
            self.time_summary,
            self.frequency_summary,
            self.time_position,
            self.frequency_position,
        ):
            nn.init.trunc_normal_(parameter, std=0.02)

    def _encode_branch(
        self,
        features: torch.Tensor,
        patch: nn.Conv2d,
        summary: nn.Parameter,
        position: nn.Parameter,
        blocks: nn.ModuleList,
    ) -> torch.Tensor:
        tokens = patch(features).flatten(2).transpose(1, 2)
        summary_token = summary.expand(features.shape[0], -1, -1)
        tokens = torch.cat((tokens, summary_token), dim=1) + position
        residual = None
        for block in blocks:
            tokens, residual = block(tokens, residual)
        return tokens

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 4 or features.shape[1:] != (4, 224, 16):
            raise ValueError(
                f"expected features with shape [B, 4, 224, 16], got {tuple(features.shape)}"
            )
        time = self._encode_branch(
            features,
            self.time_patch,
            self.time_summary,
            self.time_position,
            self.time_blocks,
        )
        frequency = self._encode_branch(
            features,
            self.frequency_patch,
            self.frequency_summary,
            self.frequency_position,
            self.frequency_blocks,
        )
        time_update = self.time_attention(time, frequency)
        fusion = self.fusion_attention(time_update, frequency)
        return (time + fusion)[:, -1]
