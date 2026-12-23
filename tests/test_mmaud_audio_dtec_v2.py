import math

import torch
from torch.nn.functional import interpolate, l1_loss

from thesis.mmaud.audio_transforms import audio_collate
from thesis.mmaud.models.audio_dtec_v2 import AudioDTECV2Encoder, _selective_scan
from thesis.mmaud.models.audio_factory import build_audio_model


def test_selective_scan_matches_official_recurrence():
    inputs = torch.tensor([[[1.0, 2.0]]])
    delta = torch.zeros_like(inputs)
    decay = torch.tensor([[-2.0]])
    input_state = torch.tensor([[[3.0, 4.0]]])
    output_state = torch.tensor([[[5.0, 6.0]]])
    skip = torch.tensor([0.5])
    delta_bias = torch.tensor([math.log(math.expm1(1.0))])

    output = _selective_scan(
        inputs,
        delta,
        decay,
        input_state,
        output_state,
        skip,
        delta_bias,
    )

    first_state = 3.0
    second_state = math.exp(-2.0) * first_state + 4.0 * 2.0
    expected = torch.tensor([[[first_state * 5.0 + 0.5, second_state * 6.0 + 1.0]]])
    torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-6)


def test_encoder_structure_and_xyz_forward_backward_are_finite():
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(0)
        model = build_audio_model("av-dtec-v2")
        encoder = model.encoder
        assert isinstance(encoder, AudioDTECV2Encoder)
        assert encoder.embedding_dim == 192
        assert encoder.t_patch_embed.kernel_size == (14, 16)
        assert encoder.t_patch_embed.stride == (14, 1)
        assert encoder.f_patch_embed.kernel_size == (224, 1)
        assert encoder.f_patch_embed.stride == (1, 1)
        assert len(encoder.t_backbone) == len(encoder.f_backbone) == 12
        assert encoder.t_abs_pos_embed.shape == (1, 17, 192)
        assert encoder.f_abs_pos_embed.shape == (1, 17, 192)
        assert encoder.cross_attention_converge_t.heads == 6
        assert encoder.cross_attention_converge_tf.heads == 6
        assert [(layer.in_features, layer.out_features) for layer in model.head] == [
            (192, 512),
            (512, 3),
        ]

        features = torch.randn(1, 4, 224, 16, requires_grad=True)
        with torch.no_grad():
            assert encoder.t_patch_embed(features).shape == (1, 192, 16, 1)
            assert encoder.f_patch_embed(features).shape == (1, 192, 1, 16)
        xyz = model(features)
        assert xyz.shape == (1, 3)
        assert torch.isfinite(xyz).all()
        l1_loss(xyz, torch.ones_like(xyz)).backward()

        assert torch.isfinite(features.grad).all()
        assert features.grad.abs().sum() > 0
        for name, parameter in model.named_parameters():
            if name.startswith("encoder.f_backbone.11."):
                assert parameter.grad is None, name
            else:
                assert parameter.grad is not None, name
                assert torch.isfinite(parameter.grad).all(), name
    finally:
        torch.set_num_threads(previous_threads)


def test_v2_per_channel_normalization_before_resize(monkeypatch):
    amplitudes = torch.ones(4, 1, 32)
    amplitudes[0, 0, 16] = 2
    amplitudes[0, 0, 17] = 4
    amplitudes[1] = 3 * amplitudes[0]

    def fake_stft(*_args, **_kwargs):
        return torch.complex(amplitudes, torch.zeros_like(amplitudes))

    monkeypatch.setattr(torch, "stft", fake_stft)
    collate = audio_collate("av-dtec-v2")
    collate.mel = torch.ones(1, 1)
    batch = collate([{"audio": torch.zeros(4, 8)}])

    expected = torch.zeros(1, 1, 1, 32)
    expected[0, 0, 0, 16] = 3 / 15
    expected[0, 0, 0, 17] = 1
    expected = interpolate(
        expected,
        size=(224, 16),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )[0]

    torch.testing.assert_close(batch["audio"][0, :2], expected.expand(2, -1, -1))
    torch.testing.assert_close(batch["audio"][0, 2:], torch.zeros_like(batch["audio"][0, 2:]))
    assert 0 < expected.max() < 1
    assert 0 < batch["audio"].max() < 1
