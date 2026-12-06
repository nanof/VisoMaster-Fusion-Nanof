"""Face shaping must warp uint8 crops; CUDA grid_sample has no Byte kernel."""

from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from app.processors.frame_edits import FrameEdits


def _kps() -> np.ndarray:
    return np.array(
        [[8, 10], [24, 10], [16, 16], [12, 24], [20, 24]], dtype=np.float32
    )


def _params() -> dict:
    return {
        "FaceShapingEnableToggle": True,
        "FaceShapingFaceSlimSlider": 80,
        "FaceShapingChinSlimSlider": 70,
        "FaceShapingForeheadSlider": 30,
        "FaceShapingChinLengthSlider": 60,
        "FaceShapingFaceLengthSlider": 40,
    }


def test_face_shaping_uint8_keeps_dtype_and_shape():
    edits = FrameEdits(MagicMock())
    img = torch.arange(3 * 32 * 32, dtype=torch.uint8).reshape(3, 32, 32)
    out = edits.apply_face_shaping_gpu(img, _kps(), _params())
    assert out.dtype == torch.uint8
    assert out.shape == img.shape
    assert not torch.equal(out, img)


def test_face_shaping_float_stays_float():
    edits = FrameEdits(MagicMock())
    img = torch.arange(3 * 32 * 32, dtype=torch.float32).reshape(3, 32, 32)
    out = edits.apply_face_shaping_gpu(img, _kps(), _params())
    assert out.dtype == torch.float32
    assert out.shape == img.shape


def test_face_shaping_uint8_cuda_when_available():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    edits = FrameEdits(MagicMock())
    img = torch.arange(3 * 32 * 32, dtype=torch.uint8, device="cuda").reshape(3, 32, 32)
    out = edits.apply_face_shaping_gpu(img, _kps(), _params())
    assert out.dtype == torch.uint8
    assert out.device.type == "cuda"
    assert out.shape == img.shape
