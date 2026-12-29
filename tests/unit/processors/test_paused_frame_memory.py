"""A paused frame must not depend on the frame or image shown before it."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from app.processors.video_processor import VideoProcessor
from app.processors.workers import frame_worker
from app.processors.workers.frame_worker import FrameWorker

CONTROL = {"ManualRotationEnableToggle": False}


class _Reached(Exception):
    """Carries the landmarks that go on to the swap."""


def _paused_worker(landmarks: dict[int, np.ndarray]) -> SimpleNamespace:
    button = SimpleNamespace(isChecked=lambda: True)
    worker = SimpleNamespace(
        main_window=SimpleNamespace(
            swapfacesButton=button, editFacesButton=button, target_faces={"1": None}
        ),
        video_processor=SimpleNamespace(file_type="video"),
        lock=threading.Lock(),
        parameters={},
        frame_number=0,
        is_pool_worker=False,
        precomputed_bboxes=None,
        _MIN_FACE_PIXELS=20,
        _reset_sequential_rotate_stabilizer=lambda: None,
        _musetalk_apply_before_swap=lambda img, control: img,
        _arc_model_for_detected_embeddings=lambda control: "arc",
    )
    worker.models_processor = SimpleNamespace(
        run_detect=lambda *args, **kwargs: (
            np.array([[100.0, 100.0, 300.0, 300.0]], dtype=np.float32),
            landmarks[worker.frame_number][None].copy(),
            np.empty((0, 68, 2), dtype=np.float32),
        )
    )
    return worker


@pytest.fixture
def landmarks_used(monkeypatch):
    def reached(kps, *_args):
        raise _Reached(kps)

    monkeypatch.setattr(frame_worker, "is_detected_face_eligible_for_matching", reached)
    monkeypatch.setattr(frame_worker, "checked_input_face_buttons", lambda _mw: [])

    def run(worker, frame_number: int) -> np.ndarray:
        worker.frame_number = frame_number
        image = torch.zeros((3, 600, 600), dtype=torch.uint8)
        with pytest.raises(_Reached) as stop:
            FrameWorker._process_frame_standard(worker, image, CONTROL, None)
        return stop.value.args[0]

    return run


def test_stepping_uses_the_landmarks_of_the_frame_itself(landmarks_used):
    first = np.full((5, 2), 150.0, dtype=np.float32)
    second = first + 40.0
    # Stepping frames, and a batch of images, share one worker.
    worker = _paused_worker({1: first, 2: second})
    np.testing.assert_array_equal(landmarks_used(worker, 1), first)
    np.testing.assert_array_equal(landmarks_used(worker, 2), second)
    np.testing.assert_array_equal(landmarks_used(worker, 1), first)


def test_the_shared_worker_forgets_the_eyes_of_the_last_frame():
    worker = SimpleNamespace(
        _restore_eyes_close_ema={0: (0.1, 0.1)}, _restore_eyes_close_pix_max={0: 2.0}
    )
    vp = SimpleNamespace(
        _SYNC_WORKER_GPU_CACHE_ATTRS=VideoProcessor._SYNC_WORKER_GPU_CACHE_ATTRS,
        _SYNC_WORKER_FRAME_MEMORY_ATTRS=VideoProcessor._SYNC_WORKER_FRAME_MEMORY_ATTRS,
        processing=False,
        is_processing_segments=False,
        schedule_preview_gpu_cleanup=lambda: None,
    )
    VideoProcessor._finalize_sync_single_frame_worker(vp, worker)
    assert worker._restore_eyes_close_ema == {}
    assert worker._restore_eyes_close_pix_max == {}
