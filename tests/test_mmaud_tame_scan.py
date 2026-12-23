import math
from pathlib import Path

import torch

from thesis.mmaud.audio_experiment_config import read_audio_config
from thesis.mmaud.audio_transforms import audio_collate
from thesis.mmaud.models.audio_factory import build_audio_model
from thesis.mmaud.models.audio_tame import AudioTAMEEncoder, _TameScan


def test_tame_frontends_keep_four_mics_but_differ_in_gain():
    log_config = read_audio_config(Path("tame-log-mel.json"))
    minmax_config = read_audio_config(Path("tame-original.json"))
    assert log_config | {"transform": "av-dtec-v2"} == minmax_config
    assert log_config["transform"] == "av-dtec"

    waveform = 0.05 * torch.randn(4, 48_000, generator=torch.Generator().manual_seed(7))
    waveform[1] = 2 * waveform[0]
    samples = [{"audio": waveform}]
    log_mel = audio_collate(log_config["transform"])(samples)["audio"]
    minmax_mel = audio_collate(minmax_config["transform"])(samples)["audio"]

    assert log_mel.shape == minmax_mel.shape == (1, 4, 224, 16)
    difference = log_mel[0, 1] - log_mel[0, 0]
    torch.testing.assert_close(difference, torch.full_like(difference, 20 * math.log10(2)))
    torch.testing.assert_close(minmax_mel[0, 0], minmax_mel[0, 1])

    model = build_audio_model(minmax_config["model"]).eval()
    assert isinstance(model.encoder, AudioTAMEEncoder)
    with torch.inference_mode():
        xyz = model(minmax_mel)
    assert xyz.shape == (1, 3)
    assert torch.isfinite(xyz).all()


def test_scan_preserves_token_and_state_indices():
    scan = _TameScan(width=1, state_dim=3, step_rank=1)
    with torch.no_grad():
        scan.input_proj.weight.copy_(torch.arange(7, dtype=torch.float32).unsqueeze(1))
        scan.step_proj.weight.zero_()
        scan.step_proj.bias.fill_(math.log(math.expm1(1.0)))
        scan.log_decay.copy_(torch.tensor([1.0, 2.0, 3.0]).log().unsqueeze(0))
        scan.skip.fill_(0.5)

    output = scan(torch.tensor([[[2.0, 3.0]]]))

    second = 865.5 + 48 * math.exp(-1) + 120 * math.exp(-2) + 216 * math.exp(-3)
    expected = torch.tensor([[[257.0], [second]]])
    torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-6)


def test_scan_step_bias_initialization():
    torch.manual_seed(0)
    scan = _TameScan(width=384, state_dim=16, step_rank=12)

    steps = torch.nn.functional.softplus(scan.step_proj.bias.detach())

    assert steps.min() >= 0.001 - 1e-6
    assert steps.max() <= 0.1 + 1e-6


def test_encoder_forward_and_backward_are_finite():
    torch.manual_seed(0)
    encoder = AudioTAMEEncoder()
    features = torch.randn(1, 4, 224, 16, requires_grad=True)

    embedding = encoder(features)
    embedding.square().mean().backward()

    assert encoder.embedding_dim == 192
    assert embedding.shape == (1, 192)
    assert torch.isfinite(embedding).all()
    assert torch.isfinite(features.grad).all()
    assert features.grad.abs().sum() > 0
    for name, parameter in encoder.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
