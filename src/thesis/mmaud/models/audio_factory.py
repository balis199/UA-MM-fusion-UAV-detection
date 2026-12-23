"""Assemble audio encoders with a replaceable XYZ head."""

from collections import OrderedDict

from torch import nn

from thesis.mmaud.models.audio_dtec import AudioDTECEncoder
from thesis.mmaud.models.audio_dtec_v2 import AudioDTECV2Encoder
from thesis.mmaud.models.audio_fdti import AudioFDTIEncoder, AudioFDTIV2Encoder
from thesis.mmaud.models.audio_tame import AudioTAMEEncoder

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


def build_audio_model(preset: str) -> nn.Sequential:
    """Build a model that consumes the matching mel preset and predicts XYZ in meters."""
    if preset not in _ENCODERS:
        raise ValueError(f"Unknown audio model {preset!r}; choose from {AUDIO_MODELS}")
    encoder = _ENCODERS[preset]()
    if preset == "av-dtec-v2":
        head = nn.Sequential(nn.Linear(encoder.embedding_dim, 512), nn.Linear(512, 3))
        for layer in head:
            nn.init.trunc_normal_(layer.weight, std=0.02)
            nn.init.zeros_(layer.bias)
    else:
        head = nn.Linear(encoder.embedding_dim, 3)
    return nn.Sequential(OrderedDict(encoder=encoder, head=head))
