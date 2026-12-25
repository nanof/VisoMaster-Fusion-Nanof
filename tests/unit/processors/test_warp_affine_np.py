"""warp_affine_np must give the same image as kornia's warp_affine."""

import kornia.geometry.transform as kgm
import numpy as np
import pytest
import torch

from app.processors.utils import faceutil


@pytest.mark.parametrize("padding_mode", ["zeros", "border"])
@pytest.mark.parametrize("align_corners", [True, False])
@pytest.mark.parametrize("dsize", [(256, 256), (180, 300)])
def test_matches_kornia(padding_mode, align_corners, dsize):
    img = torch.rand(3, 200, 320) * 255
    angle, scale = 0.3, 1.4
    M = np.array(
        [
            [scale * np.cos(angle), scale * np.sin(angle), -60.0],
            [-scale * np.sin(angle), scale * np.cos(angle), 25.0],
        ],
        dtype=np.float32,
    )
    expected = kgm.warp_affine(
        img[None],
        torch.from_numpy(M)[None],
        dsize=dsize,
        padding_mode=padding_mode,
        align_corners=align_corners,
    )[0]
    got = faceutil.warp_affine_np(
        img, M, dsize, padding_mode=padding_mode, align_corners=align_corners
    )
    assert got.shape == expected.shape
    # float32 rounding in kornia's own inverses; 0..255 scale.
    assert (got - expected).abs().mean() < 0.02


def test_keeps_the_batch_dimension():
    img = torch.rand(2, 3, 32, 32)
    out = faceutil.warp_affine_np(img, np.eye(3)[:2], (32, 32))
    assert out.shape == img.shape
    assert torch.allclose(out, img, atol=1e-4)
