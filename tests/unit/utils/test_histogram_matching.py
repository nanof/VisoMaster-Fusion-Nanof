"""Histogram colour transfer used by AutoColor / Ending Color Transfer."""

import pytest
import torch

from app.processors.utils import faceutil


def _image(seed: int, low: float, high: float) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(3, 64, 64, generator=generator) * (high - low) + low


def test_target_takes_the_source_distribution():
    source, target = _image(0, 20, 120), _image(1, 100, 250)
    out = faceutil.histogram_matching(source, target, 100)
    for q in (0.1, 0.5, 0.9):
        expected = source.flatten(1).quantile(q, dim=1)
        assert torch.allclose(out.flatten(1).quantile(q, dim=1), expected, atol=2.0)


def test_channels_are_independent():
    source, target = _image(0, 20, 120), _image(1, 100, 250)
    full = faceutil.histogram_matching(source, target, 100)
    other = source.clone()
    other[0] = _image(2, 150, 250)[0]
    changed = faceutil.histogram_matching(other, target, 100)
    assert torch.equal(full[1:], changed[1:])
    assert not torch.allclose(full[0], changed[0], atol=5.0)


def test_blend_amount_and_dtype():
    source, target = _image(0, 20, 120), _image(1, 100, 250)
    full = faceutil.histogram_matching(source, target, 100)
    half = faceutil.histogram_matching(source, target, 50)
    assert torch.allclose(half, (target + full) / 2, atol=1e-3)
    assert torch.allclose(
        faceutil.histogram_matching(source, target, 0), target, atol=1e-3
    )
    assert faceutil.histogram_matching(
        source.byte(), target.byte(), 80
    ).is_floating_point()


def test_black_padding_is_ignored_and_kept():
    source, target = _image(0, 20, 120), _image(1, 100, 250)
    padded = target.clone()
    padded[:, :, :20] = 0
    out = faceutil.histogram_matching(source, padded, 100)
    assert torch.count_nonzero(out[:, :, :20]) == 0
    assert abs(float(out[:, :, 20:].mean() - source.mean())) < 2.0


@pytest.mark.parametrize("extra_dim", [False, True])
def test_mask_limits_both_the_statistics_and_the_change(extra_dim):
    source, target = _image(0, 20, 120), _image(1, 100, 250)
    source[:, :, 32:] = 240
    mask = torch.zeros(64, 64)
    mask[:, :32] = 1
    out = faceutil.histogram_matching_withmask(
        source, target, mask[None] if extra_dim else mask, 100
    )
    assert torch.allclose(out[:, :, 32:], target[:, :, 32:], atol=1e-3)
    assert abs(float(out[:, :, :32].mean() - source[:, :, :32].mean())) < 2.0


@pytest.mark.parametrize("empty", ["mask", "source", "target"])
def test_nothing_to_match_returns_the_target(empty):
    source, target = _image(0, 20, 120), _image(1, 100, 250)
    mask = torch.ones(64, 64)
    if empty == "mask":
        mask.zero_()
    elif empty == "source":
        source.zero_()
    else:
        target.zero_()
    out = faceutil.histogram_matching_withmask(source, target, mask, 100)
    assert torch.allclose(out, target, atol=1e-3)


def test_non_finite_pixels_do_not_spread():
    source, target = _image(0, 20, 120), _image(1, 100, 250)
    clean = faceutil.histogram_matching(source, target, 100)
    source[0, 0, 0] = float("nan")
    source[1, 0, 1] = float("inf")
    out = faceutil.histogram_matching(source, target, 100)
    assert torch.isfinite(out).all()
    assert torch.allclose(out[:, 10:], clean[:, 10:], atol=2.0)


@pytest.mark.parametrize("low,high", [(0, 51), (60, 180), (200, 255)])
def test_result_stays_inside_the_source_range(low, high):
    source = _image(0, low, high)
    for target in (source, _image(1, 0, 255), source.round()):
        out = faceutil.histogram_matching(source, target, 100)
        assert (out.amax((1, 2)) <= source.amax((1, 2)) + 0.01).all()
        assert (out.amin((1, 2)) >= source.amin((1, 2)) - 0.01).all()
