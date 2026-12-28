"""Assemble audio encoders with a replaceable XYZ head."""

import math
from collections import OrderedDict
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from thesis.mmaud.models.audio.audio_dtec import AudioDTECEncoder
from thesis.mmaud.models.audio.audio_dtec_v2 import AudioDTECV2Encoder
from thesis.mmaud.models.audio.audio_fdti import AudioFDTIEncoder, AudioFDTIV2Encoder
from thesis.mmaud.models.audio.audio_tame import AudioTAMEEncoder

GAUSSIAN_VAR_FLOOR_M2 = 1e-4
GAUSSIAN_INITIAL_VAR_M2 = 1.0


class GaussianXYZPrediction(NamedTuple):
    xyz_m: torch.Tensor
    log_var_m2: torch.Tensor


class _GaussianHead(nn.Module):
    def __init__(self, mean_head: nn.Module, embedding_dim: int) -> None:
        super().__init__()
        self.mean_head = mean_head
        self.variance_head = nn.Linear(embedding_dim, 3)
        nn.init.zeros_(self.variance_head.weight)
        initial_raw_variance = math.log(math.expm1(GAUSSIAN_INITIAL_VAR_M2 - GAUSSIAN_VAR_FLOOR_M2))
        nn.init.constant_(self.variance_head.bias, initial_raw_variance)

    def forward(self, embedding: torch.Tensor) -> GaussianXYZPrediction:
        xyz_m = self.mean_head(embedding)
        raw_variance = self.variance_head(embedding)
        if raw_variance.dtype != torch.float64:
            raw_variance = raw_variance.float()
        var_m2 = F.softplus(raw_variance) + GAUSSIAN_VAR_FLOOR_M2
        return GaussianXYZPrediction(xyz_m=xyz_m, log_var_m2=var_m2.log())


_ENCODERS = {
    "av-dtec": AudioDTECEncoder,
    "av-dtec-v2": AudioDTECV2Encoder,
    "av-fdti": AudioFDTIEncoder,
    "av-fdti-v2": AudioFDTIV2Encoder,
    "tame": AudioTAMEEncoder,
}
AUDIO_MODELS = tuple(_ENCODERS)


def audio_transform_for_model(preset: str) -> str:
    return "av-dtec" if preset == "tame" else preset


def build_audio_model(preset: str, *, head: str = "point") -> nn.Sequential:
    """Build a model that consumes the matching mel preset and predicts XYZ in meters."""
    if preset not in _ENCODERS:
        raise ValueError(f"Unknown audio model {preset!r}; choose from {AUDIO_MODELS}")
    if head not in ("point", "gaussian"):
        raise ValueError(f"Unknown audio head {head!r}; choose from ('point', 'gaussian')")
    encoder = _ENCODERS[preset]()
    if preset == "av-dtec-v2":
        mean_head = nn.Sequential(nn.Linear(encoder.embedding_dim, 512), nn.Linear(512, 3))
        for layer in mean_head:
            nn.init.trunc_normal_(layer.weight, std=0.02)
            nn.init.zeros_(layer.bias)
    else:
        mean_head = nn.Linear(encoder.embedding_dim, 3)
    if head == "gaussian":
        mean_head = _GaussianHead(mean_head, encoder.embedding_dim)
    return nn.Sequential(OrderedDict(encoder=encoder, head=mean_head))
