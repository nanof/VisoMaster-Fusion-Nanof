"""A failed virtual-camera send must not reopen the camera on every frame."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from app.processors.video_processor import VideoProcessor


class _BrokenCam:
    width, height, device = 4, 4, "fake"

    def send(self, _frame):
        raise RuntimeError("driver gone")

    def close(self):
        pass


def test_send_failure_latches_until_the_user_toggles_again():
    opened = []
    vp = SimpleNamespace(
        main_window=SimpleNamespace(control={"SendVirtCamFramesEnableToggle": True}),
        virtcam=None,
        _virtcam_error_latch=False,
    )

    def enable():
        opened.append(1)
        vp.virtcam = _BrokenCam()

    vp.enable_virtualcam = enable
    vp.disable_virtualcam = lambda: VideoProcessor.disable_virtualcam(vp)

    frame = np.zeros((4, 4, 3), np.uint8)
    for _ in range(5):
        VideoProcessor.send_frame_to_virtualcam(vp, frame)
    assert len(opened) == 1
    assert vp.virtcam is None

    vp.disable_virtualcam()  # the user switches it off and on again
    VideoProcessor.send_frame_to_virtualcam(vp, frame)
    assert len(opened) == 2
