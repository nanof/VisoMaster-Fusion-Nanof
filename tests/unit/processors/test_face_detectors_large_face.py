"""Padded retry of RetinaFace / SCRFD when a close-up face is missed."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from app.processors.face_detectors import FaceDetectors

EMPTY = (np.array([]), np.array([]), np.array([]), np.array([]))


def _detectors(outputs):
    """FaceDetectors whose RetinaFace/SCRFD return *outputs*, one per call."""
    mp = MagicMock()
    mp.main_window = SimpleNamespace(control={})
    mp.device = "cpu"
    detectors = FaceDetectors(mp)
    calls = []

    def fake(**kwargs):
        calls.append(kwargs)
        return outputs[len(calls) - 1]

    for info in detectors.detector_map.values():
        info["function"] = fake
    return detectors, calls


def _found_at(x, y):
    det = np.array([[x, y, x + 10, y + 20]], dtype=np.float32)
    kps = np.full((1, 5, 2), (x, y), dtype=np.float32)
    return det, kps, kps.copy(), np.array([0.9], dtype=np.float32)


@pytest.mark.parametrize("model", ["RetinaFace", "SCRFD"])
def test_retry_maps_detections_back_to_the_original_image(model):
    detectors, calls = _detectors([EMPTY, _found_at(150, 160)])

    det, kpss_5, kpss = detectors.run_detect(
        torch.zeros((3, 400, 400), dtype=torch.uint8), model, input_size=(640, 640)
    )[:3]

    assert len(calls) == 2
    assert calls[1]["img"].shape == (3, 600, 600)
    np.testing.assert_allclose(np.asarray(det)[0][:4], [50, 60, 60, 80])
    np.testing.assert_allclose(kpss_5[0], np.full((5, 2), (50, 60)))
    np.testing.assert_allclose(kpss[0], np.full((5, 2), (50, 60)))


@pytest.mark.parametrize(
    "model, shape, options",
    [
        ("Yolov8", (3, 400, 400), {}),
        ("RetinaFace", (3, 1080, 1920), {}),
        ("RetinaFace", (3, 400, 400), {"large_face_pad_fallback": False}),
    ],
)
def test_no_retry(model, shape, options):
    detectors, calls = _detectors([EMPTY])
    detectors.run_detect(
        torch.zeros(shape, dtype=torch.uint8), model, input_size=(640, 640), **options
    )
    assert len(calls) == 1


def test_no_retry_when_a_face_was_found():
    detectors, calls = _detectors([_found_at(10, 10)])
    detectors.run_detect(
        torch.zeros((3, 400, 400), dtype=torch.uint8),
        "RetinaFace",
        input_size=(640, 640),
    )
    assert len(calls) == 1
