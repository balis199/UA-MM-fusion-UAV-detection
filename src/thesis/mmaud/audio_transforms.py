"""CPU audio collation with fixed, comparable log-mel features.

Mel outputs use `[batch, mic, mel, time]`. Both presets keep the reference
implementations' zero-padded STFT and antialiased bilinear resize. Both use the
same one-second history for a fair comparison and a shared power reference of
1.0 with a -100 dB floor to preserve relative mic levels above the floor.
"""

from collections.abc import Callable

import numpy as np
import torch
from torch.nn.functional import interpolate
from torch.utils.data import default_collate

AUDIO_TRANSFORMS = {
    "waveform": (4, 48_000),
    "av-dtec": (4, 224, 16),
    "av-fdti": (4, 64, 64),
}

_PRESETS = {
    "av-dtec": (200, 0.0, 24_000.0, 1_024),
    "av-fdti": (20, 1_000.0, 8_000.0, 512),
}


class _MelCollate:
    def __init__(self, transform: str) -> None:
        import librosa

        n_mels, fmin, fmax, self.hop = _PRESETS[transform]
        self.transform = transform
        self.mel = torch.from_numpy(
            librosa.filters.mel(
                sr=48_000,
                n_fft=2_048,
                n_mels=n_mels,
                fmin=fmin,
                fmax=fmax,
                dtype=np.float32,
            )
        )
        self.window = torch.hann_window(2_048, periodic=True, dtype=torch.float32)

    def __call__(self, samples: list[dict]) -> dict:
        batch = default_collate(samples)
        audio = batch["audio"]
        batch_size, microphones, sample_count = audio.shape
        spectrum = torch.stft(
            audio.reshape(-1, sample_count),
            n_fft=2_048,
            hop_length=self.hop,
            window=self.window,
            pad_mode="constant",
            return_complex=True,
        )
        power = spectrum.abs().square()
        mel_power = torch.matmul(self.mel, power)
        decibels = 10.0 * torch.log10(mel_power.clamp_min(1e-10))
        images = decibels.reshape(batch_size * microphones, 1, *decibels.shape[-2:])
        output_size = AUDIO_TRANSFORMS[self.transform][-2:]
        resized = interpolate(
            images, size=output_size, mode="bilinear", align_corners=False, antialias=True
        )
        batch["audio"] = resized.reshape(batch_size, microphones, *output_size)
        return batch


def audio_collate(transform: str) -> Callable[[list[dict]], dict] | None:
    if transform == "waveform":
        return None
    if transform not in _PRESETS:
        raise ValueError(
            f"unknown audio transform {transform!r}; choose from {tuple(AUDIO_TRANSFORMS)}"
        )
    return _MelCollate(transform)
