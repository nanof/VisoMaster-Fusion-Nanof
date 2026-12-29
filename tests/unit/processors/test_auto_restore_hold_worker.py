"""Auto Restore keeps the strength of the first frames (FrameWorker side)."""

from types import SimpleNamespace

import pytest
import torch

from app.helpers.auto_restore_hold import CALIBRATION_FRAMES, AutoRestoreHold
from app.processors.workers.frame_worker import FrameWorker

FACE = torch.full((3, 16, 16), 100.0)


@pytest.fixture
def worker():
    w = FrameWorker.__new__(FrameWorker)
    w.video_processor = SimpleNamespace(
        auto_restore_hold=AutoRestoreHold(), media_path="a.mp4"
    )
    w.parameters = {}
    w._face_id_by_bucket = {}
    w.is_single_frame = False
    w.frame_number = 0
    w.searches = 0

    def search(*_args):
        w.searches += 1
        return (0.25 if w.frame_number < 100 else 0.75), 0

    w._auto_restore_search = search
    return w


def parameters(**changes):
    p = {}
    for n in ("", "2"):
        p[f"FaceRestorerEnable{n}Toggle"] = True
        p[f"FaceRestorerAutoEnable{n}Toggle"] = True
        p[f"FaceRestorerAutoHold{n}Toggle"] = True
        p[f"FaceRestorerAutoSharpAdjust{n}Slider"] = 0
    return {**p, **changes}


def run(w, frame, p, slot=1, scale=1.0, mask=False):
    w.frame_number = frame
    # As in the pipeline: the parameters are copied, so their bucket changes.
    w.parameters = {"7": dict(p)}
    bucket = w._face_restorer_param_bucket_id(face_id_str="7")
    w._forget_auto_restore_if_off(p, bucket)
    return w.face_restorer_auto(
        FACE,
        FACE,
        FACE,
        1.0,
        0.0,
        scale,
        False,
        None,
        mask,
        hold=w._auto_restore_hold_key(p, slot, bucket, scale),
    )[0]


def calibrate(w, p, slot=1):
    for i in range(CALIBRATION_FRAMES):
        run(w, i, p, slot)


def test_stops_searching_once_measured_and_pausing_shows_the_same(worker):
    p = parameters()
    calibrate(worker, p)
    assert worker.searches == CALIBRATION_FRAMES
    assert run(worker, 200, p) == 0.25
    worker.is_single_frame = True
    assert run(worker, 300, p) == 0.25
    assert worker.searches == CALIBRATION_FRAMES


def test_a_paused_frame_does_not_decide_for_the_video(worker):
    worker.is_single_frame = True
    for i in range(CALIBRATION_FRAMES * 2):
        assert run(worker, 200 + i, parameters()) == 0.75
    worker.is_single_frame = False
    assert run(worker, 0, parameters()) == 0.25


@pytest.mark.parametrize(
    "change",
    [{"FaceRestorerAutoSharpAdjustSlider": 5}, {"FaceRestorerTypeSelection": "x"}],
)
def test_new_settings_or_another_video_measure_again(worker, change):
    calibrate(worker, parameters())
    assert run(worker, 200, parameters(**change)) == 0.75
    calibrate(worker, parameters())
    worker.video_processor.media_path = "b.mp4"
    assert run(worker, 200, parameters()) == 0.75


def test_the_second_restorer_depends_on_the_first_and_not_the_reverse(worker):
    calibrate(worker, parameters(), 1)
    calibrate(worker, parameters(), 2)
    first = parameters(FaceRestorerTypeSelection="x")
    assert run(worker, 200, first, slot=2) == 0.75
    second = parameters(FaceRestorerType2Selection="x")
    assert run(worker, 201, second, slot=1) == 0.25


@pytest.mark.parametrize("slot, n, other", [(1, "", 0.75), (2, "2", 0.25)])
def test_off_and_on_measures_again(worker, slot, n, other):
    p = parameters()
    calibrate(worker, p, 1)
    calibrate(worker, p, 2)
    run(worker, 200, {**p, f"FaceRestorerAutoEnable{n}Toggle": False}, 3 - slot)
    assert run(worker, 201, p, slot) == 0.75
    # Without the first restorer, the second one works on something else.
    assert run(worker, 202, p, 3 - slot) == other


def test_option_off_or_face_not_restored_measure_every_frame(worker):
    off = parameters(FaceRestorerAutoHoldToggle=False)
    small = parameters(FaceRestorerSkipSmallFaceToggle=True)
    for p, scale in ((off, 1.0), (small, 3.0)):
        worker.searches = 0
        for i in range(30):
            run(worker, i, p, scale=scale)
        assert worker.searches == 30


def test_sharpness_mask_still_follows_each_frame(worker):
    worker.sharpness_map = lambda *_a, **_k: torch.rand(16, 16)
    p = parameters()
    calibrate(worker, p)
    first, second = (run(worker, n, p, mask=True) for n in (200, 201))
    assert first.shape == (1, 16, 16)
    assert not torch.equal(first, second)
