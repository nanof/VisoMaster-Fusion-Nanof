from types import SimpleNamespace

import pytest

from app.processors import video_processor as vp_module
from app.processors.video_processor import VideoProcessor


@pytest.fixture
def clock(monkeypatch):
    now = SimpleNamespace(value=100.0)
    monkeypatch.setattr(vp_module.time, "perf_counter", lambda: now.value)
    return now


def _vp(**overrides):
    state = dict(
        recording=True,
        is_processing_segments=False,
        current_segment_end_frame=None,
        max_frame_number=1000,
        _last_export_preview_paint=0.0,
    )
    return SimpleNamespace(**{**state, **overrides})


def _painted(vp, clock, frames, step=0.01):
    painted = []
    for frame in frames:
        if not VideoProcessor._skip_export_preview_paint(vp, frame):
            painted.append(frame)
        clock.value += step
    return painted


def test_playback_paints_every_frame(clock):
    assert _painted(_vp(recording=False), clock, range(50)) == list(range(50))


def test_recording_limits_the_preview_rate(clock):
    painted = _painted(_vp(), clock, range(100))
    assert painted[0] == 0
    assert 8 <= len(painted) <= 10


def test_slow_recording_paints_every_frame(clock):
    assert _painted(_vp(), clock, range(10), step=0.2) == list(range(10))


def test_last_frame_is_always_painted(clock):
    assert _painted(_vp(max_frame_number=5), clock, range(6)) == [0, 5]
    segment = _vp(
        recording=False, is_processing_segments=True, current_segment_end_frame=25
    )
    assert _painted(segment, clock, range(20, 26)) == [20, 25]


@pytest.mark.parametrize("method", ["Linear (GPU)", "Neural (ONNX)"])
@pytest.mark.parametrize(
    "state, interpolated",
    [
        (dict(recording=False), True),
        (dict(recording=True), False),
        (dict(recording=False, is_processing_segments=True), False),
    ],
)
def test_interpolation_is_paused_only_while_recording(method, state, interpolated):
    control = {
        "PreviewFrameGenEnableToggle": True,
        "FrameInterpolationMethodSelection": method,
    }
    vp = _vp(file_type="video", main_window=SimpleNamespace(control=control), **state)
    for name in (
        "_preview_frame_gen_wanted",
        "_preview_smooth_decouple_linear_active",
        "_preview_neural_decouple_display_active",
        "_preview_frame_interpolation_is_neural",
        "_preview_any_decouple_display_active",
    ):
        setattr(vp, name, getattr(VideoProcessor, name).__get__(vp))
    assert vp._preview_frame_gen_wanted() is interpolated
    assert vp._preview_any_decouple_display_active() is interpolated
