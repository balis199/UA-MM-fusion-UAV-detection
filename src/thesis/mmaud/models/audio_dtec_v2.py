"""Audio-only AV-DETC v2 encoder with the reference Mamba route."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def _lecun_normal_(tensor: torch.Tensor) -> torch.Tensor:
    fan_in = tensor[0].numel()
    std = math.sqrt(1.0 / fan_in) / 0.87962566103423978
    return nn.init.trunc_normal_(tensor, std=std, a=-2 * std, b=2 * std)


def _init_weights(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, (nn.Conv1d, nn.Conv2d)):
        _lecun_normal_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.LayerNorm):
        if module.bias is not None:
            nn.init.zeros_(module.bias)
        nn.init.ones_(module.weight)


def _selective_scan(
    inputs: torch.Tensor,
    delta: torch.Tensor,
    decay: torch.Tensor,
    input_state: torch.Tensor,
    output_state: torch.Tensor,
    skip: torch.Tensor,
    delta_bias: torch.Tensor,
) -> torch.Tensor:
    """Evaluate the official real-valued selective scan recurrence in torch."""
    input_dtype = inputs.dtype
    inputs = inputs.float()
    delta = delta.float()
    decay = decay.float()
    input_state = input_state.float()
    output_state = output_state.float()
    delta = F.softplus(delta + delta_bias.float()[..., None])

    batch_size, inner_dim, length = inputs.shape
    state_dim = decay.shape[1]
    delta_decay = torch.exp(torch.einsum("bdl,dn->bdln", delta, decay))
    delta_input = torch.einsum("bdl,bnl,bdl->bdln", delta, input_state, inputs)
    state = decay.new_zeros((batch_size, inner_dim, state_dim))
    outputs = []
    for index in range(length):
        state = delta_decay[:, :, index] * state + delta_input[:, :, index]
        outputs.append(torch.einsum("bdn,bn->bd", state, output_state[:, :, index]))
    output = torch.stack(outputs, dim=2)
    output = output + inputs * skip.float().view(1, -1, 1)
    return output.to(input_dtype)


class _SSM(nn.Module):
    def __init__(self, d_state: int, d_inner: int, rank: int) -> None:
        super().__init__()
        self.d_state = d_state
        self.dt_rank = rank
        self.out_norm = nn.LayerNorm(d_inner)

        state = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(d_inner, 1)
        self.A_log = nn.Parameter(state.log())

        self.dt_proj_weight = nn.Parameter(torch.empty(d_inner, rank))
        self.dt_proj_bias = nn.Parameter(torch.empty(d_inner))
        dt_init_std = rank**-0.5
        nn.init.uniform_(self.dt_proj_weight, -dt_init_std, dt_init_std)
        dt = torch.exp(
            torch.rand(d_inner) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
        ).clamp(min=0.0001)
        inverse_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj_bias.copy_(inverse_dt)

        self.x_proj = nn.Linear(d_inner, rank + 2 * d_state, bias=False)
        self.skip = nn.Parameter(torch.ones(d_inner))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        batch_size, _, length = inputs.shape
        projected = self.x_proj(inputs.transpose(1, 2))
        delta, input_state, output_state = torch.split(
            projected, [self.dt_rank, self.d_state, self.d_state], dim=2
        )
        delta = torch.einsum("blr,dr->bdl", delta, self.dt_proj_weight)
        inputs = inputs.view(batch_size, -1, length).float()
        delta = delta.contiguous().view(batch_size, -1, length).float()
        decay = -self.A_log.float().exp()
        # These are contiguous views in the active reference route, not transposes.
        input_state = input_state.contiguous().view(batch_size, self.d_state, length).float()
        output_state = output_state.contiguous().view(batch_size, self.d_state, length).float()
        output = _selective_scan(
            inputs,
            delta,
            decay,
            input_state,
            output_state,
            self.skip.float(),
            self.dt_proj_bias.float(),
        )
        output = output.permute(0, 2, 1).contiguous()
        return self.out_norm(output).to(inputs.dtype)


class _MambaBlock(nn.Module):
    def __init__(self, width: int, state_dim: int, drop_path: float) -> None:
        super().__init__()
        self.d_inner = 2 * width
        self.dt_rank = math.ceil(width / 16)
        self.norm = nn.RMSNorm(width, eps=1e-5)
        self.drop_path = drop_path
        self.in_proj = nn.Linear(width, self.d_inner * 2, bias=False)
        self.activate = nn.SiLU()
        self.conv1d = nn.Conv1d(
            self.d_inner,
            self.d_inner,
            kernel_size=3,
            padding=1,
            groups=self.d_inner,
        )
        self.ssm = _SSM(state_dim, self.d_inner, self.dt_rank)
        self.out_proj = nn.Linear(self.d_inner, width, bias=False)

    def _prenorm(self, features: torch.Tensor, residual: torch.Tensor | None):
        if residual is None:
            residual = features.float()
        else:
            mask = F.dropout(
                torch.ones_like(features[:, :1, :1]),
                p=self.drop_path,
                training=self.training,
            )
            features = features * mask
            residual = features.float() + residual.float()
        return self.norm(residual).to(features.dtype), residual

    def forward(self, features: torch.Tensor, residual: torch.Tensor | None):
        features, residual = self._prenorm(features, residual)
        features = self.in_proj(features)
        content, gate = features.chunk(2, dim=-1)
        content = self.conv1d(content.transpose(1, 2).contiguous())
        content = self.activate(content)
        output = self.ssm(content)
        output = output * self.activate(gate)
        return self.out_proj(output), residual


class _ConvergeAttention(nn.Module):
    def __init__(self, dim: int = 192, head: int = 6, proj_drop: float = 0.1) -> None:
        super().__init__()
        self.heads = head
        head_dim = dim // head
        self.scale = head_dim**-0.5
        self.norm = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, dim, bias=True)
        self.kv = nn.Linear(dim, 2 * dim, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(proj_drop)

    def forward(self, time: torch.Tensor, frequency: torch.Tensor) -> torch.Tensor:
        residual = time
        batch_size, token_count, _ = time.shape
        frequency = self.norm(frequency)
        time = self.norm(time)
        query = self.q(time)
        key, value = self.kv(frequency).chunk(2, dim=-1)
        query, key, value = (
            projected.reshape(*projected.shape[:2], self.heads, -1).permute(0, 2, 1, 3).contiguous()
            for projected in (query, key, value)
        )

        attention = (query @ key.transpose(-2, -1)) * self.scale
        attention = self.attn_drop(attention.softmax(dim=-1))
        output = (attention @ value).transpose(1, 2).reshape(batch_size, token_count, -1)
        output = self.proj(output.contiguous())
        return self.attn_drop(output) + residual


class AudioDTECV2Encoder(nn.Module):
    """Encode `[batch, 4, 224, 16]` features into the final audio summary token."""

    embedding_dim = 192

    def __init__(self) -> None:
        super().__init__()
        width = self.embedding_dim
        self.t_patch_embed = nn.Conv2d(4, width, kernel_size=(14, 16), stride=(14, 1))
        self.f_patch_embed = nn.Conv2d(4, width, kernel_size=(224, 1), stride=(1, 1))
        self.t_tocken = nn.Parameter(torch.zeros(1, 1, width))
        self.f_tocken = nn.Parameter(torch.zeros(1, 1, width))
        self.t_abs_pos_embed = nn.Parameter(torch.zeros(1, 17, width))
        self.f_abs_pos_embed = nn.Parameter(torch.zeros(1, 17, width))

        drop_rates = [0.0] + [value.item() for value in torch.linspace(0, 0.1, 12)]
        self.t_backbone = nn.ModuleList(
            [_MambaBlock(width, 16, drop_rates[index]) for index in range(12)]
        )
        self.f_backbone = nn.ModuleList(
            [_MambaBlock(width, 16, drop_rates[index]) for index in range(12)]
        )
        self.cross_attention_converge_t = _ConvergeAttention()
        self.cross_attention_converge_tf = _ConvergeAttention()

        self.apply(_init_weights)
        nn.init.trunc_normal_(self.t_tocken, std=0.02)
        nn.init.trunc_normal_(self.f_tocken, std=0.02)
        nn.init.trunc_normal_(self.t_abs_pos_embed, std=0.02)
        nn.init.trunc_normal_(self.f_abs_pos_embed, std=0.02)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim == 3:
            features = features.unsqueeze(0)
        if features.ndim != 4 or features.shape[1:] != (4, 224, 16):
            raise ValueError(
                f"expected features with shape [B, 4, 224, 16], got {tuple(features.shape)}"
            )

        time = self.t_patch_embed(features).flatten(2).transpose(1, 2)
        frequency = self.f_patch_embed(features).flatten(2).transpose(1, 2)
        batch_size = time.shape[0]
        time = torch.cat((time, self.t_tocken.expand(batch_size, -1, -1)), dim=1)
        frequency = torch.cat((frequency, self.f_tocken.expand(batch_size, -1, -1)), dim=1)
        time = time + self.t_abs_pos_embed
        frequency = frequency + self.f_abs_pos_embed

        residual_time: torch.Tensor | None = None
        residual_frequency: torch.Tensor | None = None
        for block in self.t_backbone:
            time, residual_time = block(time, residual_time)
        for block in self.f_backbone:
            frequency, residual_frequency = block(frequency, residual_frequency)

        time_update = self.cross_attention_converge_t(residual_time, residual_frequency)
        fusion = self.cross_attention_converge_tf(time_update, residual_frequency)
        # The active reference uses the final time output, but not the final frequency output.
        fusion = time + fusion
        return fusion[:, -1, :]
