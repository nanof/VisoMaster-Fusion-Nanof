"""Fast affine paths used once per face and frame during playback.

They must give the same picture as the library calls they stand in for.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from skimage import transform as trans
from torchvision.transforms import v2

import kornia.geometry.transform as kgm

from app.processors.utils import faceutil


def _roi_for(tform, frame_h: int, frame_w: int) -> tuple[int, int, int, int]:
    m = tform.params[0:2]
    corners = np.array([[0, 0], [0, 511], [511, 0], [511, 511]])
    x = m[0][0] * corners[:, 0] + m[0][1] * corners[:, 1] + m[0][2]
    y = m[1][0] * corners[:, 0] + m[1][1] * corners[:, 1] + m[1][2]
    left = max(0, math.floor(x.min()))
    top = max(0, math.floor(y.min()))
    right = min(frame_w, math.ceil(x.max()))
    bottom = min(frame_h, math.ceil(y.max()))
    return top, bottom, left, right


def _reference(patch, tform, interpolation, frame_h, frame_w, roi):
    top, bottom, left, right = roi
    pad_w = max(0, frame_w - 512)
    pad_h = max(0, frame_h - 512)
    full = v2.functional.affine(
        v2.functional.pad(patch, (0, 0, pad_w, pad_h)),
        tform.rotation * 57.2958,
        (tform.translation[0], tform.translation[1]),
        tform.scale,
        0,
        interpolation=interpolation,
        center=(0, 0),
    )
    return full[:, top:bottom, left:right]


@pytest.mark.parametrize("frame_hw", [(720, 1280), (400, 300), (512, 512), (600, 500)])
@pytest.mark.parametrize("mode", ["bilinear", "nearest"])
def test_affine_paste_roi_matches_full_frame_warp(frame_hw, mode):
    frame_h, frame_w = frame_hw
    rng = np.random.default_rng(frame_h + (mode == "nearest"))
    torch.manual_seed(0)
    interpolation = (
        v2.InterpolationMode.BILINEAR
        if mode == "bilinear"
        else v2.InterpolationMode.NEAREST
    )
    checked = 0
    for _ in range(6):
        tform = trans.SimilarityTransform(
            scale=rng.uniform(0.2, 1.4),
            rotation=rng.uniform(-math.pi, math.pi),
            translation=(rng.uniform(0, frame_w * 0.8), rng.uniform(0, frame_h * 0.8)),
        )
        roi = _roi_for(tform, frame_h, frame_w)
        if roi[1] <= roi[0] or roi[3] <= roi[2]:
            continue
        swap = torch.rand(3, 512, 512) * 255
        opaque = torch.rand(3, 512, 512) * 255
        mask = torch.rand(1, 512, 512)

        out = faceutil.affine_paste_roi(
            [swap, opaque, mask],
            [mode, mode, "bilinear"],
            tform.rotation * 57.2958,
            (tform.translation[0], tform.translation[1]),
            tform.scale,
            (512 + max(0, frame_h - 512), 512 + max(0, frame_w - 512)),
            roi,
        )
        assert out is not None
        refs = [
            _reference(swap, tform, interpolation, frame_h, frame_w, roi),
            _reference(opaque, tform, interpolation, frame_h, frame_w, roi),
            _reference(
                mask, tform, v2.InterpolationMode.BILINEAR, frame_h, frame_w, roi
            ),
        ]
        for got, ref, m in zip(out, refs, [mode, mode, "bilinear"]):
            assert got.shape == ref.shape
            if m == "bilinear":
                assert torch.allclose(got, ref, atol=0.05, rtol=0)
            else:
                # Nearest may pick the neighbour on an exact half-pixel tie.
                assert (got != ref).float().mean().item() < 1e-3
        checked += 1
    assert checked >= 3


def test_affine_paste_roi_declines_what_it_cannot_do():
    patch = torch.rand(3, 512, 512)
    args = (0.0, (10.0, 10.0), 1.0, (720, 1280))
    # Empty region (face outside the frame).
    assert faceutil.affine_paste_roi([patch], ["bilinear"], *args, (5, 5, 0, 9)) is None
    # Integer images go through torchvision, which rounds them.
    as_uint8 = (patch * 255).to(torch.uint8)
    assert (
        faceutil.affine_paste_roi([as_uint8], ["bilinear"], *args, (0, 9, 0, 9)) is None
    )
    # Interpolation the fast path does not implement.
    assert faceutil.affine_paste_roi([patch], [""], *args, (0, 9, 0, 9)) is None


@pytest.mark.parametrize("mode", ["bilinear", "nearest"])
def test_warp_affine_cpu_matrix_matches_kornia(mode):
    rng = np.random.default_rng(3)
    torch.manual_seed(3)
    for frame_h, frame_w in ((720, 1280), (400, 300)):
        # A smooth image: on noise, nearest sampling amplifies float rounding.
        yy, xx = torch.meshgrid(
            torch.linspace(0, 255, frame_h),
            torch.linspace(0, 255, frame_w),
            indexing="ij",
        )
        img = torch.stack([yy, xx, (yy + xx) / 2]).unsqueeze(0)
        tform = trans.SimilarityTransform(
            scale=rng.uniform(0.5, 3.0),
            rotation=rng.uniform(-math.pi, math.pi),
            translation=(rng.uniform(-200, 200), rng.uniform(-200, 200)),
        )
        ref = kgm.warp_affine(
            img,
            torch.from_numpy(tform.params[0:2]).float().unsqueeze(0),
            dsize=(512, 512),
            mode=mode,
            align_corners=True,
        )
        got = faceutil.warp_affine_cpu_matrix(
            img, tform.params[0:2], (512, 512), mode=mode, align_corners=True
        )
        assert got.shape == ref.shape
        assert (got - ref).abs().max().item() < 1.0


def test_physical_cuda_count_is_asked_once(monkeypatch):
    from app.processors.models_processor import ModelsProcessor

    calls = SimpleNamespace(n=0)

    def _count():
        calls.n += 1
        return 2

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", _count)
    mp = ModelsProcessor.__new__(ModelsProcessor)
    assert mp._physical_cuda_device_count() == 2
    assert mp._physical_cuda_device_count() == 2
    assert calls.n == 1


def test_physical_cuda_count_without_gpu_is_not_cached(monkeypatch):
    from app.processors.models_processor import ModelsProcessor

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    mp = ModelsProcessor.__new__(ModelsProcessor)
    assert mp._physical_cuda_device_count() == 0
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    assert mp._physical_cuda_device_count() == 1
