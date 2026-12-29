"""Pausing on a played frame must show the faces that playback used in it.

With landmark smoothing, or detection every few frames, those faces depend on the
frames played before, so detecting them again in the paused frame gives others.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from app.processors import video_processor
from app.processors.video_processor import VideoProcessor
from app.processors.workers.frame_worker import FrameWorker, _requires_203_landmarks

SHAPE = (1080, 1920, 3)
SMOOTHING = {"KPSSmoothingEnableToggle": True, "DetectorScoreSlider": 50}


class _Processor(SimpleNamespace):
    _detection_key = VideoProcessor._detection_key
    _remember_playback_detection = VideoProcessor._remember_playback_detection
    detection_from_playback = VideoProcessor.detection_from_playback

    def play(self, frame=7, control=SMOOTHING, faces=None):
        self._remember_playback_detection(frame, SHAPE, control, faces or _faces())

    def pause(self, frame=7, shape=SHAPE, control=SMOOTHING, needs_203=False):
        return self.detection_from_playback(frame, shape, control, needs_203=needs_203)


def _faces(value=5.0, kpss_203=None, track_ids=()):
    return (
        np.full((1, 4), value, np.float32),
        np.full((1, 5, 2), value, np.float32),
        np.empty((0, 68, 2), np.float32),
        kpss_203,
        None if track_ids is None else list(track_ids),
    )


@pytest.fixture
def vp():
    return _Processor(
        media_path="a.mp4",
        media_rotation=0,
        file_type="video",
        is_processing_segments=False,
        _playback_detections=OrderedDict(),
        _playback_detections_lock=threading.Lock(),
    )


def test_the_paused_frame_gets_the_faces_of_playback(vp):
    vp.play()
    bboxes, kpss_5, *_ = vp.pause()
    np.testing.assert_array_equal(kpss_5, _faces()[1])
    # The worker scales them in place for small frames.
    kpss_5 *= 2
    np.testing.assert_array_equal(vp.pause()[1], _faces()[1])


@pytest.mark.parametrize(
    "control, remembered",
    [
        ({"KPSSmoothingEnableToggle": False, "FaceDetectionIntervalSlider": 1}, False),
        ({"KPSSmoothingEnableToggle": False, "FaceDetectionIntervalSlider": 3}, True),
        (SMOOTHING, True),
    ],
)
def test_only_where_faces_depend_on_earlier_frames(vp, control, remembered):
    vp.play(control=control)
    assert (vp.pause(control=control) is not None) is remembered


def test_not_reused_for_anything_else(vp):
    vp.play()
    assert vp.pause(frame=8) is None
    assert vp.pause(shape=(540, 960, 3)) is None
    assert vp.pause(control={**SMOOTHING, "DetectorScoreSlider": 60}) is None
    assert vp.pause(control={**SMOOTHING, "ManualRotationEnableToggle": True}) is None
    assert vp.pause(needs_203=True) is None  # Playback did not look for them
    vp.is_processing_segments = True  # The first frame of a recorded segment
    assert vp.pause() is None
    vp.is_processing_segments = False
    vp.media_path = "b.mp4"
    assert vp.pause() is None
    vp.media_path, vp.file_type = "a.mp4", "image"
    assert vp.pause() is None


def test_frames_played_without_detection_are_not_remembered(vp):
    vp.play(faces=_faces(track_ids=None))
    assert vp.pause() is None


def test_the_memory_is_bounded(vp, monkeypatch):
    monkeypatch.setattr(video_processor, "_PLAYBACK_DETECTIONS_MAX", 2)
    for frame in (1, 2, 3):
        vp.play(frame)
    assert list(vp._playback_detections) == [2, 3]


def test_the_worker_uses_them_once(monkeypatch):
    """The worker is shared by all stepped frames, so nothing may stay in it."""
    found = iter([_faces(), None])
    worker = SimpleNamespace(
        name="w",
        frame=np.zeros(SHAPE, np.uint8),
        frame_number=7,
        stop_event=threading.Event(),
        main_window=MagicMock(parameters={}, control={}, target_faces={}),
        video_processor=SimpleNamespace(
            detection_from_playback=lambda *args, **kwargs: next(found)
        ),
        is_pool_worker=False,
    )
    used = []

    def process():
        assert worker._detected_bboxes is None
        assert worker._detected_kpss is None
        assert worker._detected_kpss_5 is None
        worker._detected_bboxes = worker._detected_kpss = "of this frame"
        worker._detected_kpss_5 = "of this frame"
        used.append(worker.precomputed_kpss_5)

    worker._detected_bboxes = worker._detected_kpss = "of another frame"
    worker._detected_kpss_5 = "of another frame"
    worker.process_and_emit_task = process
    worker._set_precomputed_detection = lambda detection: (
        FrameWorker._set_precomputed_detection(worker, detection)
    )
    FrameWorker.run(worker)
    assert worker.precomputed_kpss_5 is None
    FrameWorker.run(worker)
    np.testing.assert_array_equal(used[0], _faces()[1])
    assert used[1] is None


def test_which_features_need_the_203_landmarks():
    editor = {"1": {"FaceEditorEnableToggle": True}}
    assert _requires_203_landmarks(editor, True)
    assert not _requires_203_landmarks(editor, False)
    assert _requires_203_landmarks({"1": {"AutoMouthExpressionEnableToggle": 1}}, False)
    assert not _requires_203_landmarks({"1": {}}, True)
