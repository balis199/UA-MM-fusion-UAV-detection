"""CPU audio collation with fixed-size mel features.

Mel outputs use `[batch, mic, mel, time]`. AV-DTEC v2 and AV-FDTI v2
min-max scale mel power per mic before resizing. The original presets use
a shared dB reference with a -100 dB floor to preserve relative mic levels
above the floor.
"""

from collections.abc import Callable

import numpy as np
import torch
from torch.nn.functional import interpolate
from torch.utils.data import default_collate

AUDIO_TRANSFORMS = {
    "waveform": (4, 48_000),
    "av-dtec": (4, 224, 16),
    "av-dtec-v2": (4, 224, 16),
    "av-fdti": (4, 64, 64),
    "av-fdti-v2": (4, 64, 64),
}

_DTEC_MEL = (200, 0.0, 24_000.0, 1_024)
_FDTI_MEL = (20, 1_000.0, 8_000.0, 512)
_PRESETS = {
    "av-dtec": _DTEC_MEL,
    "av-dtec-v2": _DTEC_MEL,
    "av-fdti": _FDTI_MEL,
    "av-fdti-v2": _FDTI_MEL,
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
        if self.transform in ("av-dtec-v2", "av-fdti-v2"):
            minimum = mel_power.amin(dim=(-2, -1), keepdim=True)
            span = mel_power.amax(dim=(-2, -1), keepdim=True) - minimum
            features = (mel_power - minimum) / span.masked_fill(span == 0, 1)
        else:
            features = 10.0 * torch.log10(mel_power.clamp_min(1e-10))
        images = features.reshape(batch_size * microphones, 1, *features.shape[-2:])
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
