"""Assemble audio encoders with a replaceable XYZ head."""

from collections import OrderedDict

from torch import nn

from thesis.mmaud.models.audio_dtec import AudioDTECEncoder
from thesis.mmaud.models.audio_fdti import AudioFDTIEncoder


def build_audio_model(preset: str) -> nn.Sequential:
    """Build a model that consumes the matching log-mel preset and predicts XYZ in meters."""
    encoders = {"av-dtec": AudioDTECEncoder, "av-fdti": AudioFDTIEncoder}
    if preset not in encoders:
        raise ValueError(f"Unknown audio model {preset!r}; choose from {tuple(encoders)}")
    encoder = encoders[preset]()
    return nn.Sequential(OrderedDict(encoder=encoder, head=nn.Linear(encoder.embedding_dim, 3)))
